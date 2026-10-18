"""
Eğitim Sonrası Kuantizasyon ve Model Sıkıştırma (Post-Training Quantization - PTQ).

Bu modül, büyük dil modellerinin bellek ayak izini 4 kata kadar küçülten ve
çıkarım verimliliğini artıran endüstri standardı kuantizasyon tekniklerini sunar:
1. Simetrik INT8 AbsMax Kuantizasyonu (Symmetric INT8 AbsMax)
2. Asimetrik INT8 Sıfır Noktası Kuantizasyonu (Asymmetric INT8 Min-Max / Zero-Point)
3. FP8 (E4M3) Emülasyonu
4. Bellek Verimli Kuantize Katman (QuantizedLinear)
5. Model Geneli Kuantizasyon Dönüştürücüsü (quantize_model)
6. Kuantizasyon Hata ve SQNR (Signal-to-Quantization-Noise Ratio) Analitiği
"""

import math
from typing import Optional, Tuple, Dict, Any, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_int8_absmax(tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Simetrik INT8 AbsMax Kuantizasyonu.

    Aralık: [-128, 127]
    Ölçek: scale = 127.0 / max(|tensor|)
    Kuantize: q = clamp(round(tensor * scale), -128, 127)
    """
    max_val = torch.max(torch.abs(tensor)).clamp(min=1e-8)
    scale = 127.0 / max_val
    q = torch.clamp(torch.round(tensor * scale), -128, 127).to(torch.int8)
    return q, scale


def dequantize_int8_absmax(q_tensor: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    Simetrik INT8 AbsMax Geri Kuantizasyonu (Dequantization).
    """
    return q_tensor.to(torch.float32) / scale


def quantize_int8_asymmetric(tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Asimetrik INT8 Sıfır Noktası Kuantizasyonu (Zero-Point / Min-Max).

    Aralık: [-128, 127] (256 seviye)
    Ölçek: scale = 255.0 / (max - min)
    Sıfır Noktası: zero_point = round(-min * scale) - 128
    """
    min_val = torch.min(tensor)
    max_val = torch.max(tensor)
    range_val = (max_val - min_val).clamp(min=1e-8)

    scale = 255.0 / range_val
    zero_point = torch.round(-min_val * scale) - 128
    zero_point = torch.clamp(zero_point, -128, 127)

    q = torch.clamp(torch.round(tensor * scale) + zero_point, -128, 127).to(torch.int8)
    return q, scale, zero_point


def dequantize_int8_asymmetric(
    q_tensor: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor
) -> torch.Tensor:
    """
    Asimetrik INT8 Geri Kuantizasyonu.
    """
    return (q_tensor.to(torch.float32) - zero_point.to(torch.float32)) / scale


def simulate_fp8_e4m3(tensor: torch.Tensor) -> torch.Tensor:
    """
    Hopper/Blackwell mimarilerinde yaygınlaşan FP8 E4M3 formatının sayısal emülasyonu.
    Maksimum temsil edilebilir değer: 448.0.
    """
    max_val = torch.max(torch.abs(tensor)).clamp(min=1e-8)
    scale = 448.0 / max_val
    scaled = tensor * scale
    # 3-bit mantissa = 8 discrete values per power-of-2 octave
    # Simüle edilmiş yuvarlama
    clamped = torch.clamp(scaled, -448.0, 448.0)
    exp = torch.floor(torch.log2(torch.abs(clamped).clamp(min=1e-5)))
    mantissa_step = torch.pow(2.0, exp - 3.0)
    simulated = torch.round(clamped / mantissa_step) * mantissa_step
    return simulated / scale


def calculate_quantization_metrics(
    original: torch.Tensor, dequantized: torch.Tensor
) -> Dict[str, float]:
    """
    Kuantizasyon doğruluğunu ölçmek için hata analitiği:
    MSE, MAE, Kosinüs Benzerliği ve SQNR (dB).
    """
    orig_f = original.detach().float()
    deq_f = dequantized.detach().float()

    mse = float(F.mse_loss(orig_f, deq_f).item())
    mae = float(torch.mean(torch.abs(orig_f - deq_f)).item())

    # Kosinüs benzerliği
    cos_sim = float(
        F.cosine_similarity(orig_f.view(-1), deq_f.view(-1), dim=0, eps=1e-8).item()
    )

    # Signal-to-Quantization-Noise Ratio (SQNR) in decibels (dB)
    signal_power = torch.mean(orig_f**2).item()
    noise_power = max(mse, 1e-12)
    sqnr_db = float(10.0 * math.log10(max(signal_power, 1e-12) / noise_power))

    return {
        "mse": mse,
        "mae": mae,
        "cosine_similarity": cos_sim,
        "sqnr_db": sqnr_db,
    }


class QuantizedLinear(nn.Module):
    """
    Bellek Optimize Edilmiş INT8 Doğrusal Katman (Quantized Linear Layer).

    Ağırlıkları bellekte int8 tensörü olarak saklar (FP32'ye göre %75 bellek tasarrufu!).
    İleri geçiş sırasında dinamik ölçekle geri dönüştürülerek matris çarpımı gerçekleştirilir.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        mode: str = "symmetric",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.mode = mode

        # INT8 Ağırlık tensörü (bellekte 1 bayt)
        self.register_buffer(
            "weight_int8", torch.zeros((out_features, in_features), dtype=torch.int8)
        )
        self.register_buffer("scale", torch.tensor(1.0, dtype=torch.float32))

        if mode == "asymmetric":
            self.register_buffer("zero_point", torch.tensor(0.0, dtype=torch.float32))
        else:
            self.zero_point = None

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_float(
        cls, linear: nn.Linear, mode: str = "symmetric"
    ) -> "QuantizedLinear":
        """
        Mevcut bir standart nn.Linear katmanından kuantize katman oluşturur.
        """
        q_layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            mode=mode,
        )

        with torch.no_grad():
            w = linear.weight.data
            if mode == "symmetric":
                q_w, scale = quantize_int8_absmax(w)
                q_layer.weight_int8.copy_(q_w)
                q_layer.scale.copy_(scale)
            else:
                q_w, scale, zp = quantize_int8_asymmetric(w)
                q_layer.weight_int8.copy_(q_w)
                q_layer.scale.copy_(scale)
                q_layer.zero_point.copy_(zp)

            if linear.bias is not None:
                q_layer.bias.data.copy_(linear.bias.data)

        return q_layer

    def dequantize_weight(self) -> torch.Tensor:
        """
        Kuantize ağırlıkları float32'ye geri dönüştürür.
        """
        if self.mode == "symmetric":
            return dequantize_int8_absmax(self.weight_int8, self.scale)
        else:
            return dequantize_int8_asymmetric(self.weight_int8, self.scale, self.zero_point)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_float = self.dequantize_weight().to(x.dtype)
        return F.linear(x, w_float, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, mode={self.mode}, int8=True"


def quantize_model(model: nn.Module, mode: str = "symmetric") -> nn.Module:
    """
    Verilen PyTorch modelindeki tüm `nn.Linear` katmanlarını `QuantizedLinear` katmanlarıyla değiştirir.
    """
    for name, child in model.named_children():
        if isinstance(child, nn.Linear):
            # Sözlük projeksiyonları / lm_head paylaşımı varsa atla ya da kuantize et
            q_child = QuantizedLinear.from_float(child, mode=mode)
            setattr(model, name, q_child)
        else:
            quantize_model(child, mode=mode)
    return model
