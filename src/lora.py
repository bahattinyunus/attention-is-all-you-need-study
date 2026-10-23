"""
Düşük Dereceli Uyarlama (Low-Rank Adaptation - LoRA & PEFT).

Bu modül, büyük dil modellerinin yüz milyarlarca parametresini dondurarak (freeze)
yalnızca çok küçük rank değerine sahip ilave matris çiftlerini eğiten
LoRA (Low-Rank Adaptation - Hu et al., 2021) mekanizmasını sunar:
- LoRALinear: Taban doğrusal katmanı dondurup düşük dereceli (r << d) A ve B adaptörlerini bağlar.
- Ağırlık Birleştirme (Weight Merging): Çıkarım sırasında sıfır gecikme (zero-latency) için W + (alpha/r)*B*A birleştirme.
- Otomatik Model Dönüştürme (apply_lora): Belirtilen dikkat veya FFN katmanlarını otomatik LoRA'ya çevirme.
- Eğitilebilir Parametre Sayacı (count_trainable_parameters): Bellek ve parametre tasarrufu analizi.
"""

import math
from typing import List, Dict, Any, Optional, Set
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    r"""
    LoRA Doğrusal Katmanı (Low-Rank Adaptation Linear Layer).

    Matematiksel Formül:
    $h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B \cdot A) x$

    Burada:
    - $W_0 \in \mathbb{R}^{d_{out} \times d_{in}}$: Dondurulmuş (frozen, requires_grad=False) taban model ağırlığı.
    - $A \in \mathbb{R}^{r \times d_{in}}$: Gaussian rassal değerlerle ilklendirilmiş düşük dereceli matris.
    - $B \in \mathbb{R}^{d_{out} \times r}$: Başlangıçta tamamen 0 (sıfır) ile ilklendirilmiş matris.
      (Bu sayede eğitimin en başında $\Delta W = 0$ olur ve modelin orijinal davranışı birebir korunur).
    - $r$: Düşük derece boyutu (rank, örn. 4, 8, 16).
    - $\alpha$: Ölçekleme hiperparametresi (scaling factor = \alpha / r).

    Args:
        base_layer (nn.Linear): Dondurulacak orijinal doğrusal katman.
        r (int): LoRA rank boyutu.
        lora_alpha (float): Ölçekleme katsayısı.
        lora_dropout (float): Adaptör dropout olasılığı.
        merge_weights (bool): Başlangıçta birleştirilmiş olup olmadığı.
    """

    def __init__(
        self,
        base_layer: Optional[nn.Linear] = None,
        base_linear: Optional[nn.Linear] = None,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        merge_weights: bool = False,
    ) -> None:
        super().__init__()
        linear = base_layer if base_layer is not None else base_linear
        assert linear is not None, "base_layer veya base_linear sağlanmalıdır!"
        assert r > 0, "LoRA rank (r) pozitif bir tam sayı olmalıdır!"
        self.base_layer = linear
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r
        self.merged = False

        # Taban model ağırlıklarını dondur
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        # LoRA Adaptör Parametreleri
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features)))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r)))

        # Dropout katmanı
        self.dropout = nn.Dropout(lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        self._reset_parameters()

        if merge_weights:
            self.merge()

    def _reset_parameters(self) -> None:
        # A matrisi Kaiming uniform ile ilklendirilir
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B matrisi kesinlikle SIFIR olarak ilklendirilir (böylece ilk adımda Delta W = 0)
        nn.init.zeros_(self.lora_B)

    def merge(self) -> None:
        """
        Adaptör ağırlıklarını taban katman ağırlığına ekler (W = W0 + scaling * B @ A).
        Çıkarım (inference) aşamasında sıfır hesaplama ek yükü sağlar.
        """
        if self.merged:
            return
        with torch.no_grad():
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.data.add_(delta_w)
            self.merged = True

    def unmerge(self) -> None:
        """
        Birleştirilmiş adaptör ağırlıklarını taban katmandan geri çıkarır.
        Eğitimi devam ettirmek için kullanılır.
        """
        if not self.merged:
            return
        with torch.no_grad():
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.data.sub_(delta_w)
            self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        İleri geçiş.
        Eğer ağırlıklar birleştirilmişse doğrudan taban katman çalışır.
        Birleştirilmemişse h = W0*x + scaling * (x * A^T) * B^T hesaplanır.
        """
        if self.merged:
            return self.base_layer(x)

        # Orijinal dondurulmuş projeksiyon
        base_out = self.base_layer(x)

        # LoRA adaptör yolu
        # x: [..., in_features]
        # x_dropped @ lora_A.T -> [..., r]
        # ([..., r] @ lora_B.T) * scaling -> [..., out_features]
        lora_in = self.dropout(x)
        lora_out = (lora_in @ self.lora_A.T) @ self.lora_B.T
        lora_out = lora_out * self.scaling

        return base_out + lora_out

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, r={self.r}, alpha={self.lora_alpha}, merged={self.merged}"


def apply_lora_to_model(
    model: nn.Module,
    target_modules: Optional[List[str]] = None,
    r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
) -> nn.Module:
    """
    Verilen modeldeki hedef doğrusal modülleri (örn: 'w_q', 'w_v', 'w_k', 'w_o')
    otomatik olarak LoRALinear katmanları ile değiştirir ve diğer tüm ağırlıkları dondurur.

    Args:
        model (nn.Module): Hedef Transformer modeli.
        target_modules (List[str]): LoRA uygulanacak katman adları (varsayılan: ['w_q', 'w_v']).
        r (int): LoRA rank boyutu.
        lora_alpha (float): Ölçek katsayısı.
        lora_dropout (float): Dropout oranı.

    Returns:
        nn.Module: LoRA entegre edilmiş ve geri kalanı dondurulmuş model.
    """
    if target_modules is None:
        target_modules = ["w_q", "w_v"]

    target_set: Set[str] = set(target_modules)

    # Önce modelin tüm parametrelerini dondur
    for param in model.parameters():
        param.requires_grad = False

    def _replace_module(parent: nn.Module):
        for name, child in parent.named_children():
            if isinstance(child, nn.Linear) and any(target in name for target in target_set):
                # Bulundu: LoRALinear ile değiştir
                lora_layer = LoRALinear(
                    base_layer=child,
                    r=r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                )
                setattr(parent, name, lora_layer)
            else:
                _replace_module(child)

    _replace_module(model)
    return model


def merge_lora_weights(model: nn.Module) -> None:
    """Model içerisindeki tüm LoRALinear katmanlarının ağırlıklarını taban ağırlıklarla birleştirir."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()


def unmerge_lora_weights(model: nn.Module) -> None:
    """Model içerisindeki tüm LoRALinear katmanlarının ağırlıklarını geri ayırır."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge()


def count_trainable_parameters(model: nn.Module) -> Dict[str, Any]:
    """
    Modeldeki toplam, eğitilebilir ve dondurulmuş parametre sayısını ve oranını hesaplar.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    trainable_pct = (trainable_params / max(1, total_params)) * 100.0

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "trainable_percentage": float(trainable_pct),
    }
