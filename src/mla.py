"""
Çok Başlı Gizli Dikkat Mimarisi (Multi-Head Latent Attention - DeepSeek MLA).

Bu modül, DeepSeek-V2 ve DeepSeek-V3 modellerinin merkezindeki en kritik inovasyon olan
Multi-Head Latent Attention (MLA) mimarisini uygular.

Temel Prensipler:
1. Düşük Dereceli KV Sıkıştırma (Low-Rank Key-Value Compression):
   Anahtar ve Değer tensörleri devasa MHA tensörleri yerine çok küçük bir gizli vektöre (c_t^KV) indirgenir.
2. Ayrık Döner Pozisyonel Kodlama (Decoupled Rotary Position Embedding - RoPE):
   Pozisyon bilgisi içerik temsilinden ayrı, küçük bir vektörde (k_t^R) tutulur.
3. Devasa KV-Cache Tasarrufu:
   Çıkarım sırasında her token için 2 * n_heads * d_head yerine yalnızca (d_c + d_R) boyutu önbelleğe alınır.
   Bu, KV-Cache boyutunu %85 ila %93 oranında azaltır!
"""

import math
from typing import Optional, Tuple, Dict, Any, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_variants import RotaryPositionalEmbedding


class MLALayerKVCache:
    """
    MLA için Optimize Edilmiş Sıkıştırılmış KV-Önbelleği (Compressed KV-Cache).

    Standart KV önbelleği tüm başlar için K ve V tensörlerini [B, H, Seq, d_k] saklarken;
    MLA önbelleği yalnızca sıkıştırılmış latent c_kv tensörünü [B, Seq, d_c] ve
    ayrık RoPE anahtarını [B, Seq, d_R] saklar.
    """

    def __init__(self, max_batch_size: int, max_seq_len: int, d_c: int, d_r: int, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        self.d_c = d_c
        self.d_r = d_r
        self.c_kv_cache = torch.zeros((max_batch_size, max_seq_len, d_c), device=device, dtype=dtype)
        self.k_rope_cache = torch.zeros((max_batch_size, max_seq_len, d_r), device=device, dtype=dtype)
        self.cur_len = 0

    def update(self, c_kv_new: torch.Tensor, k_rope_new: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Yeni token için sıkıştırılmış önbelleği günceller.
        """
        b, seq_len, _ = c_kv_new.shape
        start = self.cur_len
        end = start + seq_len

        self.c_kv_cache[:b, start:end] = c_kv_new
        self.k_rope_cache[:b, start:end] = k_rope_new
        self.cur_len = end

        return self.c_kv_cache[:b, :end], self.k_rope_cache[:b, :end]

    def reset(self) -> None:
        self.cur_len = 0
        self.c_kv_cache.zero_()
        self.k_rope_cache.zero_()


class MultiHeadLatentAttention(nn.Module):
    r"""
    Multi-Head Latent Attention (DeepSeek MLA).

    Formülasyon:
    - Sıkıştırılmış KV: $c_t^{KV} = W^{DKV} x_t$  (Boyut: $d_c$)
    - Yukarı Projeksiyon: $k_t^C = W^{UK} c_t^{KV}, \quad v_t^C = W^{UV} c_t^{KV}$
    - Sıkıştırılmış Q: $c_t^Q = W^{DQ} x_t$ (opsiyonel) -> $q_t^C = W^{UQ} c_t^Q$
    - Ayrık RoPE: $q_t^R = \text{RoPE}(W^{QR} x_t), \quad k_t^R = \text{RoPE}(W^{KR} x_t)$
    - Birleşik Dikkat Skoru: $\text{Skor} = \frac{q^C (k^C)^T + q^R (k^R)^T}{\sqrt{d_k + d_R}}$

    Args:
        d_model (int): Model gizli boyutu.
        num_heads (int): Sorgu başı sayısı (H).
        d_k (int): Baş başına boyut.
        d_c (int): Sıkıştırılmış KV gizli uzay boyutu (latent dimension, d_c << H * d_k).
        d_r (int): Ayrık RoPE boyutu (decoupled RoPE dimension).
        dropout (float): Dropout olasılığı.
    """

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        d_k: int = 64,
        d_c: int = 128,
        d_r: int = 32,
        max_seq_len: int = 2048,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_k
        self.d_c = d_c
        self.d_r = d_r
        self.scale = 1.0 / math.sqrt(d_k + d_r)

        # 1. Düşük Dereceli KV Sıkıştırma (Down-projection)
        self.w_dkv = nn.Linear(d_model, d_c, bias=False)
        # KV Yukarı Projeksiyon (Up-projection)
        self.w_uk = nn.Linear(d_c, num_heads * d_k, bias=False)
        self.w_uv = nn.Linear(d_c, num_heads * d_k, bias=False)

        # 2. Sorgu Projeksiyonu
        self.w_q = nn.Linear(d_model, num_heads * d_k, bias=False)

        # 3. Ayrık RoPE Projeksiyonları
        self.w_qr = nn.Linear(d_model, num_heads * d_r, bias=False)
        self.w_kr = nn.Linear(d_model, d_r, bias=False)
        self.rope = RotaryPositionalEmbedding(dim=d_r, max_seq_len=max_seq_len)

        # 4. Çıkış Projeksiyonu
        self.w_o = nn.Linear(num_heads * d_k, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[MLALayerKVCache] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        MLA İleri Geçişi.

        Args:
            x (torch.Tensor): Girdi tensörü [Batch, Seq_Len, d_model]
            causal_mask (Optional[torch.Tensor]): Nedensellik maskesi
            kv_cache (Optional[MLALayerKVCache]): MLA sıkıştırılmış önbelleği
            start_pos (int): Önbellek başlangıç indeksi

        Returns:
            output (torch.Tensor): [Batch, Seq_Len, d_model]
            attn_weights (torch.Tensor): [Batch, num_heads, Seq_Len, Full_Seq_Len]
        """
        batch_size, seq_len, _ = x.shape

        # 1. İçerik ve Pozisyon Sorguları
        # q_c: [B, H, S, d_k]
        q_c = self.w_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        # q_r: [B, H, S, d_r]
        q_r = self.w_qr(x).view(batch_size, seq_len, self.num_heads, self.d_r).transpose(1, 2)

        # 2. Sıkıştırılmış KV Gizli Vektörü (c_kv) ve Ayrık RoPE Anahtarı (k_r)
        c_kv = self.w_dkv(x)  # [B, S, d_c]
        k_r = self.w_kr(x).view(batch_size, 1, seq_len, self.d_r)  # [B, 1, S, d_r]

        # RoPE Rotasyonu
        q_r, k_r = self.rope(q_r, k_r, seq_len=seq_len, offset=start_pos)
        k_r_token = k_r.squeeze(1)  # [B, S, d_r]

        # 3. Önbellek Yönetimi
        if kv_cache is not None:
            c_kv, k_r_token = kv_cache.update(c_kv, k_r_token)
        full_seq_len = c_kv.size(1)

        # 4. Yukarı Projeksiyon ile Anahtar ve Değerlerin Üretilmesi
        # k_c: [B, H, S_k, d_k]
        k_c = self.w_uk(c_kv).view(batch_size, full_seq_len, self.num_heads, self.d_k).transpose(1, 2)
        # v_c: [B, H, S_k, d_k]
        v_c = self.w_uv(c_kv).view(batch_size, full_seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # k_r_full: [B, 1, S_k, d_r] -> yayınlama (broadcasting) ile tüm başlara paylaşılır
        k_r_full = k_r_token.unsqueeze(1)

        # 5. İkili Dikkat Skoru Hesaplaması: (İçerik Skoru + Pozisyonel Skor)
        # score_c: [B, H, S_q, S_k]
        score_c = torch.matmul(q_c, k_c.transpose(-2, -1))
        # score_r: [B, H, S_q, S_k]
        score_r = torch.matmul(q_r, k_r_full.transpose(-2, -1))

        scores = (score_c + score_r) * self.scale

        if causal_mask is not None:
            scores = scores + causal_mask

        attn_weights = F.softmax(scores, dim=-1)
        if self.dropout is not None:
            attn_weights = self.dropout(attn_weights)

        # 6. Değerlerle Çarpım ve Birleştirme
        context = torch.matmul(attn_weights, v_c)  # [B, H, S_q, d_k]
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.num_heads * self.d_k)
        output = self.w_o(context)

        return output, attn_weights

    @staticmethod
    def calculate_kv_cache_savings(num_heads: int, d_k: int, d_c: int, d_r: int) -> Dict[str, float]:
        """
        Standart MHA ile DeepSeek MLA arasındaki token başına önbellek tasarrufunu hesaplar.
        """
        mha_cache_elements = 2 * num_heads * d_k
        mla_cache_elements = d_c + d_r
        reduction_ratio = (1.0 - (mla_cache_elements / mha_cache_elements)) * 100.0

        return {
            "mha_elements_per_token": float(mha_cache_elements),
            "mla_elements_per_token": float(mla_cache_elements),
            "compression_factor": float(mha_cache_elements / mla_cache_elements),
            "memory_reduction_percent": float(reduction_ratio),
        }
