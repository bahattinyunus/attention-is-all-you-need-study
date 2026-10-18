"""
Post-Training Quantization (INT8 & FP8) Birim Testleri.
"""

import pytest
import torch
import torch.nn as nn
from src.quantization import (
    quantize_int8_absmax,
    dequantize_int8_absmax,
    quantize_int8_asymmetric,
    dequantize_int8_asymmetric,
    simulate_fp8_e4m3,
    calculate_quantization_metrics,
    QuantizedLinear,
    quantize_model,
)


def test_quantize_int8_absmax_accuracy():
    torch.manual_seed(42)
    tensor = torch.randn(64, 128)

    q, scale = quantize_int8_absmax(tensor)
    deq = dequantize_int8_absmax(q, scale)

    assert q.dtype == torch.int8
    metrics = calculate_quantization_metrics(tensor, deq)

    # INT8 kuantizasyonu yüksek benzerlik (SQNR > 30 dB, Cosine > 0.99) sağlamalıdır
    assert metrics["cosine_similarity"] > 0.99
    assert metrics["sqnr_db"] > 30.0
    assert metrics["mae"] < 0.05


def test_quantize_int8_asymmetric_accuracy():
    torch.manual_seed(42)
    # Pozitif kayık (asimetrik) veri
    tensor = torch.randn(64, 128) + 3.5

    q, scale, zp = quantize_int8_asymmetric(tensor)
    deq = dequantize_int8_asymmetric(q, scale, zp)

    assert q.dtype == torch.int8
    metrics = calculate_quantization_metrics(tensor, deq)

    assert metrics["cosine_similarity"] > 0.99
    assert metrics["sqnr_db"] > 30.0


def test_quantized_linear_layer():
    torch.manual_seed(42)
    orig_linear = nn.Linear(32, 64, bias=True)
    q_linear = QuantizedLinear.from_float(orig_linear, mode="symmetric")

    x = torch.randn(4, 32)
    orig_out = orig_linear(x)
    q_out = q_linear(x)

    assert q_out.shape == orig_out.shape
    metrics = calculate_quantization_metrics(orig_out, q_out)
    assert metrics["cosine_similarity"] > 0.99


def test_quantize_entire_model():
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 8),
    )

    q_model = quantize_model(model, mode="symmetric")
    assert isinstance(q_model[0], QuantizedLinear)
    assert isinstance(q_model[2], QuantizedLinear)

    x = torch.randn(2, 16)
    out = q_model(x)
    assert out.shape == (2, 8)


def test_fp8_simulation_bounds():
    torch.manual_seed(42)
    tensor = torch.randn(32, 32) * 50.0  # Geniş aralıklı tensör
    fp8_sim = simulate_fp8_e4m3(tensor)

    assert fp8_sim.shape == tensor.shape
    assert torch.max(torch.abs(fp8_sim)) <= 448.0
    metrics = calculate_quantization_metrics(tensor, fp8_sim)
    assert metrics["cosine_similarity"] > 0.98

