"""
YaRN Uzun Bağlam RoPE Genişletmesi Birim Testleri.
"""

import pytest
import torch
from src.yarn import YaRNRotaryEmbedding


def test_yarn_frequency_bands_and_mscale():
    dim = 32
    max_seq_len = 2048
    scaling_factor = 8.0

    yarn = YaRNRotaryEmbedding(
        dim=dim,
        max_seq_len=max_seq_len,
        scaling_factor=scaling_factor,
        base=10000.0,
    )

    # Sıcaklık çarpanı mscale > 1.0 olmalıdır
    assert yarn.mscale > 1.0
    assert yarn.inv_freq.shape == (dim // 2,)
    # Genişletilmiş önbellek uzunluğu
    expected_cache_len = int(max_seq_len * scaling_factor)
    assert yarn.cos_cached.shape == (1, 1, expected_cache_len, dim)
    assert yarn.sin_cached.shape == (1, 1, expected_cache_len, dim)


def test_yarn_forward_rotation():
    torch.manual_seed(42)
    b, h, s, d_k = 2, 4, 16, 32
    yarn = YaRNRotaryEmbedding(dim=d_k, max_seq_len=64, scaling_factor=4.0)

    q = torch.randn(b, h, s, d_k)
    k = torch.randn(b, h, s, d_k)

    q_rot, k_rot = yarn(q, k, seq_len=s, offset=0)

    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape
    # Döndürülmüş tensör orijinalden farklı olmalıdır
    assert not torch.allclose(q, q_rot)
    assert not torch.allclose(k, k_rot)


def test_yarn_high_frequency_preservation():
    dim = 64
    yarn = YaRNRotaryEmbedding(dim=dim, max_seq_len=2048, scaling_factor=4.0)
    # En yüksek frekans boyutu (ilk boyut i=0): ters frekans orijinal 1.0 olmalıdır
    assert torch.isclose(yarn.inv_freq[0], torch.tensor(1.0), atol=1e-4)
