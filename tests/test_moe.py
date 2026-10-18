"""
Sparse Mixture of Experts (MoE) Birim Testleri.
"""

import pytest
import torch
from src.moe import TopKGating, SparseMoEFFN, MoEDecoderBlock, DecoderOnlyMoE


def test_topk_gating_shapes_and_weights():
    torch.manual_seed(42)
    batch_size = 2
    seq_len = 8
    d_model = 64
    num_experts = 4
    top_k = 2

    gating = TopKGating(d_model=d_model, num_experts=num_experts, top_k=top_k, noisy_gating=False)
    x = torch.randn(batch_size, seq_len, d_model)

    weights, indices, aux_loss, z_loss = gating(x)

    # Şekil kontrolleri
    assert weights.shape == (batch_size * seq_len, top_k)
    assert indices.shape == (batch_size * seq_len, top_k)

    # Ağırlıkların toplamı 1.0 olmalıdır (softmax)
    weights_sum = torch.sum(weights, dim=-1)
    assert torch.allclose(weights_sum, torch.ones_like(weights_sum), atol=1e-5)

    # İndeksler [0, num_experts - 1] aralığında olmalıdır
    assert (indices >= 0).all() and (indices < num_experts).all()

    # Kayıplar skaler ve pozitif olmalıdır
    assert aux_loss.ndim == 0 and aux_loss.item() >= 0.0
    assert z_loss.ndim == 0 and z_loss.item() >= 0.0


def test_sparse_moe_ffn_forward_and_backward():
    torch.manual_seed(42)
    b, s, d = 2, 4, 32
    moe_ffn = SparseMoEFFN(d_model=d, d_ff=64, num_experts=4, top_k=2, expert_type="swiglu")

    x = torch.randn(b, s, d, requires_grad=True)
    out, aux_l, z_l = moe_ffn(x)

    assert out.shape == (b, s, d)
    total_loss = out.sum() + aux_l + z_l
    total_loss.backward()

    assert x.grad is not None
    assert x.grad.shape == x.shape


def test_decoder_only_moe_causal_forward():
    torch.manual_seed(42)
    vocab_size = 100
    b, s = 2, 8
    model = DecoderOnlyMoE(
        vocab_size=vocab_size,
        d_model=32,
        num_layers=2,
        num_heads=4,
        num_experts=4,
        top_k=2,
        max_seq_len=64,
    )

    input_ids = torch.randint(0, vocab_size, (b, s))
    logits, aux_loss, z_loss = model(input_ids)

    assert logits.shape == (b, s, vocab_size)
    assert not torch.isnan(logits).any()
    assert aux_loss.item() >= 0.0
    assert z_loss.item() >= 0.0


def test_moe_z_loss_gradient():
    torch.manual_seed(42)
    gating = TopKGating(d_model=32, num_experts=4, top_k=2, z_loss_coef=0.01)
    x = torch.randn(4, 32)
    weights, indices, aux_loss, z_loss = gating(x)

    z_loss.backward()
    assert gating.w_gate.weight.grad is not None
    assert torch.norm(gating.w_gate.weight.grad) > 0.0

