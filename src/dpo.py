"""
Doğrudan Tercih Optimizasyonu (Direct Preference Optimization - DPO).

Bu modül, insan geri bildirimiyle pekiştirmeli öğrenmede (RLHF) karmaşık ve kararsız
PPO (Proximal Policy Optimization) döngüsü ve harici ödül modeli (Reward Model) ihtiyacını
ortadan kaldıran Direct Preference Optimization (Rafailov et al., NeurIPS 2023) algoritmasını sunar:
- DPO Kayıp Fonksiyonu (DPO Loss): Bradley-Terry tercih modelinin analitik kapalı form çözümü.
- Örtük Ödül Hesabı (Implicit Reward Estimation): beta * log(pi / pi_ref) ödül sinyalleri.
- DPOTrainer: Politika ve dondurulmuş referans modelleriyle tercih hizalama eğitimi.
"""

from typing import Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_sequence_log_probs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Verilen logit tensöründen hedef etiketlerin dizi bazlı log-olasılık toplamını hesaplar.

    Args:
        logits (torch.Tensor): Model logitleri, [Batch, Seq_Len, Vocab_Size]
        labels (torch.Tensor): Hedef token indeksleri, [Batch, Seq_Len]
        mask (Optional[torch.Tensor]): Yanıt tokenlarını seçen ikili maske, [Batch, Seq_Len]

    Returns:
        torch.Tensor: Her bir örnek için toplam log-olasılık [Batch]
    """
    # [Batch, Seq_Len, Vocab_Size] -> Log Softmax
    log_probs = F.log_softmax(logits, dim=-1)

    # Hedef etiketlerin log olasılıklarını seç: [Batch, Seq_Len]
    per_token_logps = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

    if mask is not None:
        per_token_logps = per_token_logps * mask
        return per_token_logps.sum(dim=-1)

    return per_token_logps.sum(dim=-1)


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    Doğrudan Tercih Optimizasyonu (DPO) Kaybı.

    Matematiksel Formül:
    $\mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -\mathbb{E} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$

    Args:
        policy_chosen_logps: Politika modelinin tercih edilen (winning) yanıta verdiği log-olasılık, [Batch].
        policy_rejected_logps: Politika modelinin reddedilen (losing) yanıta verdiği log-olasılık, [Batch].
        reference_chosen_logps: Referans modelin tercih edilen yanıta verdiği log-olasılık, [Batch].
        reference_rejected_logps: Referans modelin reddedilen yanıta verdiği log-olasılık, [Batch].
        beta (float): KL ceza katsayısı (tipik olarak 0.05 - 0.5).
        label_smoothing (float): Tercih etiket gürültüsüne karşı koruyucu düzleştirme.

    Returns:
        loss (torch.Tensor): Skaler DPO kaybı.
        chosen_rewards (torch.Tensor): Tercih edilen yanıt için örtük ödül [Batch].
        rejected_rewards (torch.Tensor): Reddedilen yanıt için örtük ödül [Batch].
        reward_accuracies (torch.Tensor): Örtük ödülün doğru tarafı seçme başarı oranı (0 ya da 1).
    """
    # Politika ve Referans log-olasılık oranları (log-ratios)
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps

    # DPO Logit Farkı: beta * (log(pi_w / ref_w) - log(pi_l / ref_l))
    logits = beta * (pi_logratios - ref_logratios)

    # Sigmoid Cross-Entropy / NLL Kaybı
    if label_smoothing > 0.0:
        losses = (
            -F.logsigmoid(logits) * (1.0 - label_smoothing)
            - F.logsigmoid(-logits) * label_smoothing
        )
    else:
        losses = -F.logsigmoid(logits)

    loss = losses.mean()

    # Örtük (Implicit) Ödüller
    # r_hat = beta * (log pi(y|x) - log ref(y|x))
    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps).detach()
    reward_accuracies = (chosen_rewards > rejected_rewards).float().mean()

    return loss, chosen_rewards, rejected_rewards, reward_accuracies


class DPOTrainer:
    """
    DPO Eğitim Yöneticisi (Direct Preference Optimization Trainer).

    Politika modeli (eğitilen model) ile dondurulmuş referans modelini
    eşgüdümlü yöneterek insan tercih verileri üzerinde hizalama eğitimi yapar.
    """

    def __init__(
        self,
        policy_model: nn.Module,
        reference_model: nn.Module,
        optimizer: torch.optim.Optimizer,
        beta: float = 0.1,
        max_grad_norm: float = 1.0,
    ) -> None:
        self.policy_model = policy_model
        self.reference_model = reference_model
        self.optimizer = optimizer
        self.beta = beta
        self.max_grad_norm = max_grad_norm

        # Referans modeli kesinlikle dondur ve eval moduna al
        self.reference_model.eval()
        for param in self.reference_model.parameters():
            param.requires_grad = False

    def train_step(
        self,
        chosen_input_ids: torch.Tensor,
        rejected_input_ids: torch.Tensor,
        chosen_labels: torch.Tensor,
        rejected_labels: torch.Tensor,
        chosen_mask: Optional[torch.Tensor] = None,
        rejected_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Tek bir DPO optimizasyon adımı yürütür.

        Args:
            chosen_input_ids: Tercih edilen tam girdi dizisi, [Batch, Seq_Len]
            rejected_input_ids: Reddedilen tam girdi dizisi, [Batch, Seq_Len]
            chosen_labels: Tercih edilen yanıt hedef etiketleri, [Batch, Seq_Len]
            rejected_labels: Reddedilen yanıt hedef etiketleri, [Batch, Seq_Len]

        Returns:
            Dict[str, float]: Adım metrikleri (loss, chosen_reward, rejected_reward, accuracy, margin)
        """
        self.policy_model.train()
        self.optimizer.zero_grad()

        # 1. Politika modeli ileri geçişleri
        policy_chosen_out = self.policy_model(chosen_input_ids)
        policy_chosen_logits = (
            policy_chosen_out[0] if isinstance(policy_chosen_out, tuple) else policy_chosen_out
        )
        policy_chosen_logps = compute_sequence_log_probs(
            policy_chosen_logits, chosen_labels, mask=chosen_mask
        )

        policy_rejected_out = self.policy_model(rejected_input_ids)
        policy_rejected_logits = (
            policy_rejected_out[0] if isinstance(policy_rejected_out, tuple) else policy_rejected_out
        )
        policy_rejected_logps = compute_sequence_log_probs(
            policy_rejected_logits, rejected_labels, mask=rejected_mask
        )

        # 2. Dondurulmuş Referans modeli ileri geçişleri (grad kapalı)
        with torch.no_grad():
            ref_chosen_out = self.reference_model(chosen_input_ids)
            ref_chosen_logits = (
                ref_chosen_out[0] if isinstance(ref_chosen_out, tuple) else ref_chosen_out
            )
            ref_chosen_logps = compute_sequence_log_probs(
                ref_chosen_logits, chosen_labels, mask=chosen_mask
            )

            ref_rejected_out = self.reference_model(rejected_input_ids)
            ref_rejected_logits = (
                ref_rejected_out[0] if isinstance(ref_rejected_out, tuple) else ref_rejected_out
            )
            ref_rejected_logps = compute_sequence_log_probs(
                ref_rejected_logits, rejected_labels, mask=rejected_mask
            )

        # 3. DPO Kaybı ve Ödül Metrikleri
        loss, chosen_rewards, rejected_rewards, accuracy = dpo_loss(
            policy_chosen_logps=policy_chosen_logps,
            policy_rejected_logps=policy_rejected_logps,
            reference_chosen_logps=ref_chosen_logps,
            reference_rejected_logps=ref_rejected_logps,
            beta=self.beta,
        )

        # 4. Geri yayılım ve gradyan kırpma
        loss.backward()
        if self.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), self.max_grad_norm)
        self.optimizer.step()

        margin = (chosen_rewards - rejected_rewards).mean().item()

        return {
            "loss": loss.item(),
            "chosen_reward": chosen_rewards.mean().item(),
            "rejected_reward": rejected_rewards.mean().item(),
            "reward_margin": margin,
            "accuracy": accuracy.item(),
        }
