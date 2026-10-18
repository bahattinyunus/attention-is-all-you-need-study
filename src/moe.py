"""
Seyrek Uzmanlar Karışımı Mimarisi (Sparse Mixture of Experts - MoE).

Bu modül, modern sınır modellerin (Mixtral 8x7B, DeepSeek-V2/V3, Switch Transformer, Qwen-MoE)
temel taşı olan Seyrek Uzmanlar Karışımı (Sparse MoE) mimarisini uygular:
- Top-K Yönlendirici (Top-K Router / Gating Network)
- Gürültülü Yönlendirme (Noisy Top-K Gating)
- Yardımcı Yük Dengeleme Kaybı (Auxiliary Load Balancing Loss)
- Yönlendirici Z-Kaybı (Router Z-Loss)
- Çoklu Uzman İleri Besleme Bloğu (SparseMoEFFN)
- MoE Destekli Dekoder Bloğu ve DecoderOnlyMoE Dil Modeli
"""

import math
from typing import Optional, Tuple, Dict, Any, List, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modern_layers import RMSNorm, SwiGLU
from .residual_norm import LayerNorm
from .feed_forward import PositionwiseFeedForward
from .attention_variants import (
    GroupedQueryAttention,
    RotaryPositionalEmbedding,
    apply_rotary_emb,
)
from .kv_cache import LayerKVCache


class TopKGating(nn.Module):
    r"""
    Top-K Uzman Seçimli Yönlendirici Ağ (Top-K Gating Network).

    Her token için uzman uygunluk skorlarını hesaplar, en yüksek K uzmanı seçer
    ve yük dengeleme (load balancing) ile z-kaybı (z-loss) değerlerini üretir.

    Matematiksel Formülasyon:
    1. Ham Skorlar: $H(x) = x \cdot W_g + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma^2)$
    2. Top-K Seçimi: $\text{TopK}(H(x), k)$
    3. Normalizasyon: $P(x)_i = \frac{\exp(H(x)_i)}{\sum_{j \in \text{TopK}} \exp(H(x)_j)}$
    4. Yük Dengeleme Kaybı: $\mathcal{L}_{aux} = \alpha \cdot N \sum_{i=1}^N f_i \cdot P_i$
    5. Router Z-Kaybı: $\mathcal{L}_z = \beta \cdot \frac{1}{T} \sum_{t=1}^T \log^2\left(\sum_{i=1}^N \exp(H(x)_{t,i})\right)$

    Args:
        d_model (int): Model girdi/çıktı gizli boyutu.
        num_experts (int): Toplam uzman (expert) sayısı.
        top_k (int): Token başına etkinleştirilecek uzman sayısı (varsayılan: 2).
        noisy_gating (bool): Eğitim sırasında gürültü eklenip eklenmeyeceği.
        noise_epsilon (float): Gürültü ölçek çarpanı.
        aux_loss_coef (float): Yük dengeleme kaybı katsayısı (alpha).
        z_loss_coef (float): Router z-kaybı katsayısı (beta).
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int = 2,
        noisy_gating: bool = True,
        noise_epsilon: float = 1e-2,
        aux_loss_coef: float = 0.01,
        z_loss_coef: float = 0.001,
    ) -> None:
        super().__init__()
        assert 1 <= top_k <= num_experts, "top_k, 1 ile num_experts arasında olmalıdır!"
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.noisy_gating = noisy_gating
        self.noise_epsilon = noise_epsilon
        self.aux_loss_coef = aux_loss_coef
        self.z_loss_coef = z_loss_coef

        self.w_gate = nn.Linear(d_model, num_experts, bias=False)
        if noisy_gating:
            self.w_noise = nn.Linear(d_model, num_experts, bias=False)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Yönlendirme skorlarını ve kayıpları hesaplar.

        Args:
            x (torch.Tensor): Girdi tensörü, [Batch, Seq_Len, d_model] veya [Num_Tokens, d_model].

        Returns:
            topk_weights (torch.Tensor): Seçilen uzmanların normalize ağırlıkları [Tokens, top_k].
            topk_indices (torch.Tensor): Seçilen uzman indeksleri [Tokens, top_k].
            aux_loss (torch.Tensor): Skaler yardımcı yük dengeleme kaybı.
            z_loss (torch.Tensor): Skaler yönlendirici z-kaybı.
        """
        orig_shape = x.shape
        flat_x = x.view(-1, self.d_model)  # [Tokens, d_model]
        num_tokens = flat_x.size(0)

        # 1. Ham Logitlerin Hesaplanması
        clean_logits = self.w_gate(flat_x)  # [Tokens, num_experts]

        if self.training and self.noisy_gating:
            raw_noise_std = self.w_noise(flat_x)
            noise_std = F.softplus(raw_noise_std) + self.noise_epsilon
            eps = torch.randn_like(clean_logits)
            logits = clean_logits + eps * noise_std
        else:
            logits = clean_logits

        # 2. Router Z-Loss: Logitlerin aşırı büyümesini engelleyerek sayısal kararlılık sağlar
        # z_loss = mean( (log(sum(exp(logits))))^2 )
        log_sum_exp = torch.logsumexp(logits, dim=-1)
        z_loss = self.z_loss_coef * torch.mean(log_sum_exp**2)

        # 3. Tüm uzmanlar üzerinden Softmax olasılıkları (Yük dengeleme için)
        routing_probs = F.softmax(logits, dim=-1)  # [Tokens, num_experts]

        # 4. Top-K Seçimi
        topk_logits, topk_indices = torch.topk(logits, self.top_k, dim=-1)  # [Tokens, top_k]
        topk_weights = F.softmax(topk_logits, dim=-1)  # [Tokens, top_k]

        # 5. Yardımcı Yük Dengeleme Kaybı (Switch / ST-MoE formülasyonu)
        # f_i: her uzmana yönlendirilen tokenların oranı
        # P_i: her uzman için ortalama yönlendirme olasılığı
        # L_aux = alpha * num_experts * sum_i(f_i * P_i)
        mask = torch.zeros_like(routing_probs).scatter_(-1, topk_indices, 1.0)
        tokens_per_expert = torch.mean(mask, dim=0)  # [num_experts] (f_i)
        mean_prob_per_expert = torch.mean(routing_probs, dim=0)  # [num_experts] (P_i)

        aux_loss = self.aux_loss_coef * self.num_experts * torch.sum(
            tokens_per_expert * mean_prob_per_expert
        )

        return topk_weights, topk_indices, aux_loss, z_loss


class SparseMoEFFN(nn.Module):
    """
    Seyrek Çok Uzmanlı İleri Beslemeli Ağ (Sparse MoE Feed-Forward Network).

    Gelen her token için TopKGating üzerinden en uygun K adet uzman seçilir.
    Tokenlar yalnızca seçilen uzmanlara yönlendirilip çıktıları ağırlıklandırılarak toplanır.

    Args:
        d_model (int): Model gizli boyutu.
        d_ff (int): Uzmanların ara katman boyutu (SwiGLU veya FFN).
        num_experts (int): Toplam uzman sayısı (örn. 8).
        top_k (int): Token başına aktif uzman sayısı (örn. 2).
        expert_type (str): 'swiglu' veya 'ffn'.
        dropout (float): Dropout oranı.
        noisy_gating (bool): Gürültülü yönlendirme kullanımı.
        aux_loss_coef (float): Yük dengeleme katsayısı.
        z_loss_coef (float): Router z-kaybı katsayısı.
    """

    def __init__(
        self,
        d_model: int = 512,
        d_ff: Optional[int] = None,
        num_experts: int = 8,
        top_k: int = 2,
        expert_type: str = "swiglu",
        dropout: float = 0.0,
        noisy_gating: bool = True,
        aux_loss_coef: float = 0.01,
        z_loss_coef: float = 0.001,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_type = expert_type

        # Gating yönlendirici
        self.gating = TopKGating(
            d_model=d_model,
            num_experts=num_experts,
            top_k=top_k,
            noisy_gating=noisy_gating,
            aux_loss_coef=aux_loss_coef,
            z_loss_coef=z_loss_coef,
        )

        # Uzman ağları
        if d_ff is None:
            d_ff = int(2 * 4 * d_model / 3) if expert_type == "swiglu" else 4 * d_model

        if expert_type == "swiglu":
            self.experts = nn.ModuleList(
                [SwiGLU(d_model=d_model, d_ff=d_ff, dropout=dropout, bias=False) for _ in range(num_experts)]
            )
        else:
            self.experts = nn.ModuleList(
                [PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout) for _ in range(num_experts)]
            )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Tokenları uzmanlara yönlendirir ve ağırlıklı toplamını hesaplar.

        Args:
            x (torch.Tensor): [Batch, Seq_Len, d_model]

        Returns:
            output (torch.Tensor): [Batch, Seq_Len, d_model]
            aux_loss (torch.Tensor): Skaler yük dengeleme kaybı
            z_loss (torch.Tensor): Skaler router z-kaybı
        """
        orig_shape = x.shape
        flat_x = x.view(-1, self.d_model)  # [Num_Tokens, d_model]
        num_tokens = flat_x.size(0)

        topk_weights, topk_indices, aux_loss, z_loss = self.gating(flat_x)
        # topk_weights: [Num_Tokens, top_k]
        # topk_indices: [Num_Tokens, top_k]

        out = torch.zeros_like(flat_x)

        # Uzmanlar üzerinde yineleme yaparak hesaplama
        # Her uzmana atanmış olan tokenları toplu olarak filtreleriz
        for expert_id, expert in enumerate(self.experts):
            # Bu uzmanın seçildiği token indekslerini bul: [Tokens, top_k] == expert_id
            token_idx, k_idx = torch.where(topk_indices == expert_id)
            if token_idx.numel() == 0:
                continue

            # İlgili tokenların girdisi
            expert_in = flat_x[token_idx]
            expert_out = expert(expert_in)

            # Ağırlıklandırma
            weights = topk_weights[token_idx, k_idx].unsqueeze(-1)
            out.index_add_(0, token_idx, expert_out * weights)

        out = out.view(orig_shape)
        return out, aux_loss, z_loss


class MoEDecoderBlock(nn.Module):
    """
    Seyrek Uzmanlar Karışımı (MoE) Destekli Modern Decoder Bloğu.

    Standart yoğun (dense) FFN yerine SparseMoEFFN katmanı içerir.
    Pre-LN (RMSNorm) ve RoPE destekli Dikkat Mekanizması ile çalışır.
    """

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        num_kv_heads: Optional[int] = None,
        d_ff: Optional[int] = None,
        num_experts: int = 8,
        top_k: int = 2,
        dropout: float = 0.0,
        norm_type: str = "rmsnorm",
        expert_type: str = "swiglu",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.d_k = d_model // num_heads

        # Dikkat projeksiyonları
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, self.num_kv_heads * self.d_k, bias=False)
        self.w_v = nn.Linear(d_model, self.num_kv_heads * self.d_k, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        # Normalizasyon
        if norm_type == "rmsnorm":
            self.norm1 = RMSNorm(d_model, eps=eps)
            self.norm2 = RMSNorm(d_model, eps=eps)
        else:
            self.norm1 = LayerNorm(d_model, eps=eps)
            self.norm2 = LayerNorm(d_model, eps=eps)

        # MoE FFN Bloğu
        self.moe_ffn = SparseMoEFFN(
            d_model=d_model,
            d_ff=d_ff,
            num_experts=num_experts,
            top_k=top_k,
            expert_type=expert_type,
            dropout=dropout,
        )

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[RotaryPositionalEmbedding] = None,
        causal_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[LayerKVCache] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        İleri geçiş.

        Returns:
            out (torch.Tensor): [Batch, Seq_Len, d_model]
            aux_loss (torch.Tensor): Yük dengeleme kaybı
            z_loss (torch.Tensor): Router z-kaybı
        """
        batch_size, seq_len, _ = x.shape

        # 1. Dikkat Katmanı (Pre-LN)
        h = self.norm1(x)

        q = self.w_q(h).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(h).view(batch_size, seq_len, self.num_kv_heads, self.d_k).transpose(1, 2)
        v = self.w_v(h).view(batch_size, seq_len, self.num_kv_heads, self.d_k).transpose(1, 2)

        if rope is not None:
            q, k = rope(q, k, seq_len=seq_len, offset=start_pos)

        if kv_cache is not None:
            k, v = kv_cache.update(k, v)

        if self.num_queries_per_kv > 1:
            k = k.repeat_interleave(self.num_queries_per_kv, dim=1)
            v = v.repeat_interleave(self.num_queries_per_kv, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if causal_mask is not None:
            scores = scores + causal_mask

        attn_weights = F.softmax(scores, dim=-1)
        if self.dropout is not None:
            attn_weights = self.dropout(attn_weights)

        attn_out = torch.matmul(attn_weights, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        attn_out = self.w_o(attn_out)

        # 1. Artık Bağlantı
        x = x + attn_out

        # 2. MoE Katmanı (Pre-LN)
        norm_x = self.norm2(x)
        moe_out, aux_loss, z_loss = self.moe_ffn(norm_x)

        # 2. Artık Bağlantı
        x = x + moe_out

        return x, aux_loss, z_loss


class DecoderOnlyMoE(nn.Module):
    """
    Sınır Düzeyi Seyrek MoE Büyük Dil Modeli (Mixtral 8x7B / DeepSeek Tarzı).

    Gömme katmanı, MoE blokları, RMSNorm ve çıktı logit projeksiyonunu birleştirir.
    Eğitim sırasında toplam kayba `total_loss = ce_loss + aux_loss + z_loss` eklenerek
    tüm uzmanların dengeli öğrenmesi garanti altına alınır.
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        num_kv_heads: Optional[int] = None,
        d_ff: Optional[int] = None,
        num_experts: int = 8,
        top_k: int = 2,
        max_seq_len: int = 2048,
        dropout: float = 0.0,
        norm_type: str = "rmsnorm",
        expert_type: str = "swiglu",
        rope_base: float = 10000.0,
        tie_word_embeddings: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.max_seq_len = max_seq_len
        self.num_experts = num_experts
        self.top_k = top_k

        # Token gömme
        self.embed_tokens = nn.Embedding(vocab_size, d_model)

        # RoPE
        d_k = d_model // num_heads
        self.rope = RotaryPositionalEmbedding(dim=d_k, max_seq_len=max_seq_len, base=rope_base)

        # MoE Katmanları
        self.layers = nn.ModuleList(
            [
                MoEDecoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    num_kv_heads=self.num_kv_heads,
                    d_ff=d_ff,
                    num_experts=num_experts,
                    top_k=top_k,
                    dropout=dropout,
                    norm_type=norm_type,
                    expert_type=expert_type,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )

        # Final norm
        if norm_type == "rmsnorm":
            self.norm = RMSNorm(d_model, eps=eps)
        else:
            self.norm = LayerNorm(d_model, eps=eps)

        # Çıkış projeksiyonu (LM Head)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        kv_caches: Optional[List[LayerKVCache]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        İleri geçiş.

        Args:
            input_ids: [Batch, Seq_Len]
            start_pos: Başlangıç konumu (KV-cache adımı)
            kv_caches: Katman bazlı KV-Cache listesi

        Returns:
            logits: [Batch, Seq_Len, vocab_size]
            total_aux_loss: Toplam yük dengeleme kaybı
            total_z_loss: Toplam router z-kaybı
        """
        batch_size, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)  # [B, S, d_model]

        # Nedensellik maskesi (Causal Mask)
        if seq_len > 1:
            causal_mask = torch.full(
                (seq_len, seq_len), float("-inf"), device=input_ids.device, dtype=x.dtype
            )
            causal_mask = torch.triu(causal_mask, diagonal=1)
            causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, S, S]
        else:
            causal_mask = None

        total_aux_loss = torch.tensor(0.0, device=input_ids.device, dtype=x.dtype)
        total_z_loss = torch.tensor(0.0, device=input_ids.device, dtype=x.dtype)

        for i, layer in enumerate(self.layers):
            cache_i = kv_caches[i] if kv_caches is not None else None
            x, aux_l, z_l = layer(
                x,
                rope=self.rope,
                causal_mask=causal_mask,
                kv_cache=cache_i,
                start_pos=start_pos,
            )
            total_aux_loss = total_aux_loss + aux_l
            total_z_loss = total_z_loss + z_l

        x = self.norm(x)
        logits = self.lm_head(x)

        return logits, total_aux_loss, total_z_loss
