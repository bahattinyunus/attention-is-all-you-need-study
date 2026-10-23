"""
Çoklu Token Tahmini Mimarisi (Multi-Token Prediction - MTP).

Bu modül, Meta (Gloeckle et al., 2024) ve DeepSeek-V3 mimarilerinde standart hale gelen
Multi-Token Prediction (MTP) paradigmasını uygular:
- Tekli sonraki token tahmini (Next-Token Prediction - NTP) yerine aynı anda M adet gelecekteki tokenı (t+1, t+2, ..., t+M) tahmin etme.
- Paylaşımlı Kelime Gömmeleri (Shared Embeddings) ve Çıktı Başlığı (Shared LM Head).
- Çoklu Başlı Kayıp Fonksiyonu (MTP Weighted Loss).
- Spekülatif Çıkarım için Doğrudan Aday Üretimi (Zero-Cost Speculative Drafting).
"""

from typing import List, Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modern_layers import RMSNorm
from .decoder_only import DecoderOnlyBlock


class MTPPredictionHead(nn.Module):
    """
    K. Adım Çoklu Token Tahmin Bloğu (k-th Multi-Token Prediction Head).

    Önceki temsil vektörü h_t^(k-1) ile k. adımdaki token gömmesini e(x_(t+k))
    birleştirip projeksiyondan geçirir ve k+1. token tahmin logitlerini üretir.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        num_kv_heads: Optional[int] = None,
        d_ff: Optional[int] = None,
        norm_type: str = "rmsnorm",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        # Temsil ve token gömme birleştirme projeksiyonu: [2 * d_model] -> [d_model]
        self.proj_in = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm = RMSNorm(d_model, eps=eps)

        # MTP Transformer bloğu
        self.block = DecoderOnlyBlock(
            d_model=d_model,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            d_ff=d_ff,
            norm_type=norm_type,
            eps=eps,
        )

    def forward(
        self,
        prev_h: torch.Tensor,
        token_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            prev_h: Önceki katman temsili [Batch, Seq_Len, d_model]
            token_embeds: İlgili token gömmeleri [Batch, Seq_Len, d_model]

        Returns:
            torch.Tensor: Yeni temsil [Batch, Seq_Len, d_model]
        """
        combined = torch.cat([prev_h, token_embeds], dim=-1)
        h = self.proj_in(combined)
        h = self.norm(h)
        out, _ = self.block(h)
        return out


class MultiTokenPredictionModel(nn.Module):
    """
    Uçtan Uca Çoklu Token Tahminli Dil Modeli (Multi-Token Prediction Language Model).

    Taban Decoder modelinin üzerine M-1 adet ilave MTP başlığı ekler.
    Model tek bir ileri geçişte t+1, t+2, ..., t+M token logitlerini eşzamanlı üretir.

    Args:
        base_model (nn.Module): Ana Decoder-Only Transformer modeli (t+1 tahmini yapar).
        num_future_tokens (int): Toplam tahmin edilecek token sayısı M (örn: 2 veya 4).
        loss_weights (Optional[List[float]]): Her MTP başlığının kayıp katsayısı lambda_k.
    """

    def __init__(
        self,
        base_model: nn.Module,
        num_future_tokens: int = 2,
        loss_weights: Optional[List[float]] = None,
    ) -> None:
        super().__init__()
        assert num_future_tokens >= 1, "num_future_tokens en az 1 olmalıdır!"
        self.base_model = base_model
        self.num_future_tokens = num_future_tokens
        self.d_model = getattr(base_model, "d_model", 512)
        self.vocab_size = getattr(base_model, "vocab_size", 32000)

        # Kayıp ağırlıkları
        if loss_weights is None:
            # Örnek: [1.0, 0.5, 0.25, ...]
            self.loss_weights = [1.0 / (2**i) for i in range(num_future_tokens)]
        else:
            assert len(loss_weights) == num_future_tokens
            self.loss_weights = loss_weights

        # İlave MTP Başlıkları (M - 1 adet)
        self.mtp_heads = nn.ModuleList()
        for _ in range(num_future_tokens - 1):
            head = MTPPredictionHead(
                d_model=self.d_model,
                num_heads=getattr(base_model, "num_heads", 8),
                num_kv_heads=getattr(base_model, "num_kv_heads", None),
            )
            self.mtp_heads.append(head)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor], Dict[str, float]]:
        """
        İleri geçiş.

        Args:
            input_ids: [Batch, Seq_Len]
            targets: [Batch, Seq_Len] (Opsiyonel, eğitimde kayıp hesabı için)

        Returns:
            all_logits: M elemanlı liste. [Logits_t+1, Logits_t+2, ..., Logits_t+M]
            total_loss: Ağırlıklı toplam kayıp (targets verilmişse)
            loss_breakdown: Her başlığın bireysel çapraz entropi kaybı
        """
        batch_size, seq_len = input_ids.shape

        # 1. Ana model ile t+1 tahmini (Base NTP)
        base_out = self.base_model(input_ids)
        main_logits = base_out[0] if isinstance(base_out, tuple) else base_out

        all_logits = [main_logits]
        loss_breakdown: Dict[str, float] = {}
        total_loss: Optional[torch.Tensor] = None

        if targets is not None:
            ce_loss_0 = F.cross_entropy(main_logits.view(-1, self.vocab_size), targets.view(-1))
            total_loss = self.loss_weights[0] * ce_loss_0
            loss_breakdown["loss_head_1 (NTP)"] = ce_loss_0.item()

        # 2. İlave MTP Başlıkları
        # Gizli temsil: embed_tokens veya normlanmış durum
        # Taban modelden embed katmanını al
        embed_tokens = getattr(self.base_model, "tok_embeddings", None) or getattr(
            self.base_model, "embed_tokens", None
        )
        lm_head = getattr(self.base_model, "lm_head", None)

        if len(self.mtp_heads) > 0 and embed_tokens is not None and lm_head is not None:
            # Başlangıç temsili olarak ana modelin son gizli durumu
            # Eğer base_model doğrudan hidden_states vermiyorsa embed projeksiyonu kullanılır
            cur_h = embed_tokens(input_ids)

            for k, mtp_head in enumerate(self.mtp_heads):
                step = k + 1  # 1-indexed (t+2, t+3, ...)

                # Hedef token gömmesi
                if targets is not None:
                    # Eğitim sırasında ground-truth tokenların gömmesi (Teacher Forcing)
                    tok_embeds = embed_tokens(targets)
                else:
                    # Çıkarım sırasında önceki başın argmax tahminleri
                    pred_tokens = torch.argmax(all_logits[-1], dim=-1)
                    tok_embeds = embed_tokens(pred_tokens)

                cur_h = mtp_head(cur_h, tok_embeds)
                head_logits = lm_head(cur_h)
                all_logits.append(head_logits)

                if targets is not None:
                    # k adım sonrasının etiketleri (kaydırılmış)
                    # targets: [Batch, Seq] -> targets[:, step:]
                    if seq_len > step:
                        shift_logits = head_logits[:, :-step, :].contiguous()
                        shift_targets = targets[:, step:].contiguous()
                        head_loss = F.cross_entropy(
                            shift_logits.view(-1, self.vocab_size), shift_targets.view(-1)
                        )
                        total_loss = total_loss + self.loss_weights[step] * head_loss
                        loss_breakdown[f"loss_head_{step + 1} (MTP)"] = head_loss.item()

        return all_logits, total_loss, loss_breakdown
