"""
LoRA ve Parametre Verimli İnce Ayar (PEFT) Birim Testleri.
"""

import pytest
import torch
import torch.nn as nn
from src.lora import (
    LoRALinear,
    apply_lora_to_model,
    merge_lora_weights,
    unmerge_lora_weights,
    count_trainable_parameters,
)
from src.decoder_only import DecoderOnlyTransformer


def test_lora_linear_forward_and_shapes():
    torch.manual_seed(42)
    in_features, out_features = 32, 64
    r = 4
    base_linear = nn.Linear(in_features, out_features, bias=True)
    lora_linear = LoRALinear(base_linear=base_linear, r=r, lora_alpha=8.0)

    x = torch.randn(2, 8, in_features)
    out = lora_linear(x)

    assert out.shape == (2, 8, out_features)
    # İlk adımda B matrisi 0 olduğu için çıktı orijinal taban katmanla tamamen aynı olmalıdır!
    base_out = base_linear(x)
    assert torch.allclose(out, base_out, atol=1e-6)


def test_lora_gradient_isolation():
    torch.manual_seed(42)
    base_linear = nn.Linear(16, 16, bias=False)
    lora_linear = LoRALinear(base_linear=base_linear, r=4)

    x = torch.randn(2, 16)
    out = lora_linear(x)
    loss = out.sum()
    loss.backward()

    # Taban model ağırlığı dondurulmuş olmalıdır (grad = None)
    assert base_linear.weight.grad is None
    # LoRA matrisleri ise gradyan almalıdır!
    assert lora_linear.lora_A.grad is not None
    assert lora_linear.lora_B.grad is not None


def test_lora_merge_unmerge_equivalence():
    torch.manual_seed(42)
    base_linear = nn.Linear(16, 16)
    lora_linear = LoRALinear(base_linear=base_linear, r=4, lora_alpha=8.0)

    # Adaptör ağırlıklarına yapay değer ata
    nn.init.normal_(lora_linear.lora_B, std=0.1)

    x = torch.randn(4, 16)
    unmerged_out = lora_linear(x)

    # Ağırlıkları birleştir
    lora_linear.merge()
    assert lora_linear.merged is True
    merged_out = lora_linear(x)

    assert torch.allclose(unmerged_out, merged_out, atol=1e-5)

    # Geri ayır
    lora_linear.unmerge()
    assert lora_linear.merged is False
    unmerged_again_out = lora_linear(x)
    assert torch.allclose(unmerged_out, unmerged_again_out, atol=1e-5)


def test_apply_lora_to_model_and_param_count():
    torch.manual_seed(42)
    model = DecoderOnlyTransformer(
        vocab_size=100,
        d_model=32,
        num_layers=2,
        num_heads=4,
        max_seq_len=64,
    )

    initial_stats = count_trainable_parameters(model)
    assert initial_stats["trainable_percentage"] == 100.0

    # LoRA uygula (sadece dikkat projeksiyonlarına)
    apply_lora_to_model(model, target_modules=["w_q", "w_v"], r=4, lora_alpha=8.0)

    stats = count_trainable_parameters(model)
    # Eğitilebilir parametre oranı dramatik şekilde düşmelidir (< %10)
    assert stats["trainable_percentage"] < 10.0
    assert stats["frozen_params"] > stats["trainable_params"]

    # Model ileri geçiş testi
    inp = torch.randint(0, 100, (2, 8))
    out = model(inp)
    logits = out[0] if isinstance(out, tuple) else out
    assert logits.shape == (2, 8, 100)


def test_lora_dropout_and_eval_mode():
    torch.manual_seed(42)
    base = nn.Linear(32, 32)
    lora = LoRALinear(base_layer=base, r=4, lora_dropout=0.5)
    nn.init.normal_(lora.lora_B, std=0.5)

    x = torch.randn(4, 32)
    lora.eval()
    out1 = lora(x)
    out2 = lora(x)
    assert torch.allclose(out1, out2, atol=1e-6)  # Eval modunda deterministik olmalıdır
