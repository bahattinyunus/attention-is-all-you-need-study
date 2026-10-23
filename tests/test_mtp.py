"""
Çoklu Token Tahmini (Multi-Token Prediction - MTP) Birim Testleri.
"""

import pytest
import torch
import torch.nn as nn
from src.mtp import MTPPredictionHead, MultiTokenPredictionModel
from src.decoder_only import DecoderOnlyTransformer


def test_mtp_prediction_head_forward():
    torch.manual_seed(42)
    b, s, d = 2, 8, 32
    head = MTPPredictionHead(d_model=d, num_heads=4, d_ff=64)

    prev_h = torch.randn(b, s, d)
    tok_emb = torch.randn(b, s, d)

    out = head(prev_h, tok_emb)
    assert out.shape == (b, s, d)


def test_mtp_model_multi_logits_and_loss():
    torch.manual_seed(42)
    vocab = 100
    b, s = 2, 8
    base_model = DecoderOnlyTransformer(
        vocab_size=vocab,
        d_model=32,
        num_layers=2,
        num_heads=4,
        max_seq_len=64,
    )

    mtp_model = MultiTokenPredictionModel(
        base_model=base_model,
        num_future_tokens=3,  # t+1, t+2, t+3 tahmini
    )

    input_ids = torch.randint(0, vocab, (b, s))
    targets = torch.randint(0, vocab, (b, s))

    all_logits, loss, loss_breakdown = mtp_model(input_ids, targets=targets)

    # 3 adet logit tensörü üretilmelidir
    assert len(all_logits) == 3
    for logits in all_logits:
        assert logits.shape == (b, s, vocab)

    assert loss is not None
    assert loss.ndim == 0
    assert len(loss_breakdown) == 3

    # Geri yayılım testi
    loss.backward()
    embed = getattr(base_model, "tok_embeddings", None) or getattr(base_model, "embed_tokens", None)
    assert embed.weight.grad is not None


def test_mtp_inference_without_targets():
    torch.manual_seed(42)
    vocab = 50
    b, s = 2, 6
    base_model = DecoderOnlyTransformer(
        vocab_size=vocab,
        d_model=32,
        num_layers=1,
        num_heads=2,
        max_seq_len=32,
    )

    mtp_model = MultiTokenPredictionModel(base_model=base_model, num_future_tokens=2)
    input_ids = torch.randint(0, vocab, (b, s))

    all_logits, loss, _ = mtp_model(input_ids, targets=None)
    assert len(all_logits) == 2
    assert loss is None
