"""
YaRN: Uzun Bağlam için Gelişmiş RoPE Genişletmesi (Yet another RoPE extensioN - Peng et al., 2023).

Bu modül, büyük dil modellerinin (LLM) bağlam penceresini (Context Window)
2,048 tokenden 32,768+ tokene performans kaybı yaşamadan genişleten
YaRN (Yet another RoPE extensioN - ICLR 2024) algoritmasını uygular:
- Frekans Bandı İnterpolasyonu (Frequency-Band Interpolation):
  * Yüksek Frekanslar: Sıfır interpolasyon (yerel dilbilgisini korur).
  * Düşük Frekanslar: Tam interpolasyon (uzak mesafeli bağlamı yakalar).
  * Orta Frekanslar: Yumuşak geçiş rampası (smooth blending).
- Dikkat Entropisi Sıcaklık Düzeltmesi (Attention Temperature Scaling):
  Uzun bağlamlarda softmax dağılımının düzleşmesini (entropy explosion) önler.
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn

from .attention_variants import apply_rotary_emb


class YaRNRotaryEmbedding(nn.Module):
    r"""
    YaRN Döner Pozisyonel Kodlama (YaRN Rotary Positional Embedding).

    Args:
        dim (int): Baş başına boyut (d_k).
        max_seq_len (int): Orijinal eğitim uzunluğu (örn: 2048).
        scaling_factor (float): Genişletme çarpanı s (örn: 4.0 veya 16.0).
        base (float): RoPE taban frekansı (varsayılan: 10000.0).
        beta_fast (float): Yüksek frekans sınır katsayısı (varsayılan: 32).
        beta_slow (float): Düşük frekans sınır katsayısı (varsayılan: 1).
        extrapolation_factor (float): Ekstrapolasyon payı (varsayılan: 1.0).
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 2048,
        scaling_factor: float = 4.0,
        base: float = 10000.0,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        extrapolation_factor: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.scaling_factor = scaling_factor
        self.base = base
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.extrapolation_factor = extrapolation_factor

        # Orijinal ters frekanslar: inv_freq = 1 / (base^(2i / dim))
        inv_freq_orig = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))

        # Dalga boyu: wavelength = 2 * pi / freq = 2 * pi * (base^(2i / dim))
        wavelength = 2.0 * math.pi / inv_freq_orig

        # Düşük ve yüksek frekans sınırları
        # low: dalga boyu max_seq_len / beta_slow olan boyut
        # high: dalga boyu max_seq_len / beta_fast olan boyut
        inv_freq_yarn = []
        for i, wl in enumerate(wavelength):
            # Yumuşak geçiş katsayısı: gamma in [0, 1]
            if wl < (max_seq_len / beta_fast):
                # Yüksek frekans: Tam ekstrapolasyon (orijinal frekans)
                gamma = 0.0
            elif wl > (max_seq_len / beta_slow):
                # Düşük frekans: Tam interpolasyon (1 / s)
                gamma = 1.0
            else:
                # Orta frekans: Lineer yumuşak geçiş rampası
                gamma = (max_seq_len / wl - beta_fast) / (beta_slow - beta_fast)

            # YaRN interpolasyon formülü: (1 - gamma) * 1.0 + gamma * (1 / s)
            scale = (1.0 - gamma) * self.extrapolation_factor + gamma / scaling_factor
            inv_freq_yarn.append(inv_freq_orig[i] * scale)

        inv_freq = torch.tensor(inv_freq_yarn, dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Dikkat Entropi Sıcaklık Düzeltmesi (Attention Temperature Scaling)
        # s > 1 olduğunda dikkat skorları sqrt(t) ile ölçeklenir
        # t = 0.1 * ln(s) + 1.0
        if scaling_factor > 1.0:
            self.mscale = float(0.1 * math.log(scaling_factor) + 1.0)
        else:
            self.mscale = 1.0

        # Genişletilmiş uzunluk için önbellek oluştur
        extended_max_len = int(max_seq_len * scaling_factor)
        t = torch.arange(extended_max_len, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # [extended_max_len, dim // 2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [extended_max_len, dim]

        # mscale çarpanı ile kosinüs ve sinüs genliği ayarlanır
        cos = emb.cos() * self.mscale
        sin = emb.sin() * self.mscale

        self.register_buffer("cos_cached", cos[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", sin[None, None, :, :], persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        seq_len: Optional[int] = None,
        offset: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        q ve k tensörlerine YaRN rotasyonunu uygular.

        Args:
            q: [Batch, num_heads, seq_len, d_k]
            k: [Batch, num_heads, seq_len, d_k]
            seq_len: Mevcut dizi uzunluğu
            offset: KV-Cache çıkarım konumu

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Döndürülmüş (q, k) tensörleri.
        """
        curr_len = q.shape[2] if seq_len is None else seq_len
        cos = self.cos_cached[:, :, offset : offset + curr_len, :]
        sin = self.sin_cached[:, :, offset : offset + curr_len, :]
        return apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
