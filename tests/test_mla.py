"""
Multi-Head Latent Attention (DeepSeek MLA) Birim Testleri.
"""

import pytest
import torch
from src.mla import MultiHeadLatentAttention, MLALayerKVCache


def test_mla_forward_shapes():
    torch.manual_seed(42)
    b, s, d = 2, 8, 64
    num_heads = 4
    d_k = 16
    d_c = 32
    d_r = 16

    mla = MultiHeadLatentAttention(
        d_model=d,
        num_heads=num_heads,
        d_k=d_k,
        d_c=d_c,
        d_r=d_r,
        max_seq_len=64,
    )

    x = torch.randn(b, s, d)
    out, attn_weights = mla(x)

    assert out.shape == (b, s, d)
    assert attn_weights.shape == (b, num_heads, s, s)

    # Softmax toplamı her sorgu için 1.0 olmalıdır
    row_sums = attn_weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_mla_kv_cache_step():
    torch.manual_seed(42)
    b, d = 1, 64
    num_heads = 4
    d_k = 16
    d_c = 32
    d_r = 16

    mla = MultiHeadLatentAttention(
        d_model=d,
        num_heads=num_heads,
        d_k=d_k,
        d_c=d_c,
        d_r=d_r,
        max_seq_len=64,
    )

    kv_cache = MLALayerKVCache(max_batch_size=b, max_seq_len=16, d_c=d_c, d_r=d_r, device=torch.device("cpu"))

    # İlk token
    tok1 = torch.randn(b, 1, d)
    out1, _ = mla(tok1, kv_cache=kv_cache, start_pos=0)
    assert out1.shape == (b, 1, d)
    assert kv_cache.cur_len == 1

    # İkinci token
    tok2 = torch.randn(b, 1, d)
    out2, _ = mla(tok2, kv_cache=kv_cache, start_pos=1)
    assert out2.shape == (b, 1, d)
    assert kv_cache.cur_len == 2


def test_mla_cache_memory_savings():
    savings = MultiHeadLatentAttention.calculate_kv_cache_savings(
        num_heads=16, d_k=64, d_c=128, d_r=32
    )

    # MHA: 2 * 16 * 64 = 2048
    # MLA: 128 + 32 = 160
    assert savings["mha_elements_per_token"] == 2048.0
    assert savings["mla_elements_per_token"] == 160.0
    assert savings["compression_factor"] > 12.0
    assert savings["memory_reduction_percent"] > 90.0
