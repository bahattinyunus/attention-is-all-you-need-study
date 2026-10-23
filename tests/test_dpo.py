"""
Doğrudan Tercih Optimizasyonu (DPO & RLHF) Birim Testleri.
"""

import pytest
import torch
import torch.nn as nn
from src.dpo import (
    compute_sequence_log_probs,
    dpo_loss,
    DPOTrainer,
)


def test_compute_sequence_log_probs():
    batch, seq, vocab = 2, 4, 10
    logits = torch.randn(batch, seq, vocab)
    labels = torch.randint(0, vocab, (batch, seq))

    logps = compute_sequence_log_probs(logits, labels)
    assert logps.shape == (batch,)
    assert (logps < 0.0).all()  # Log olasılıklar <= 0 olmalıdır


def test_dpo_loss_preference_reward():
    torch.manual_seed(42)
    batch_size = 4
    # Politika tercih edileni daha olası görsün:
    pi_w = torch.tensor([-2.0, -1.5, -3.0, -1.0])
    pi_l = torch.tensor([-5.0, -4.5, -6.0, -4.0])

    # Referans model ikisine de yakın baksın:
    ref_w = torch.tensor([-3.0, -3.0, -3.0, -3.0])
    ref_l = torch.tensor([-3.0, -3.0, -3.0, -3.0])

    loss, chosen_r, rejected_r, acc = dpo_loss(
        policy_chosen_logps=pi_w,
        policy_rejected_logps=pi_l,
        reference_chosen_logps=ref_w,
        reference_rejected_logps=ref_l,
        beta=0.1,
    )

    assert loss.ndim == 0
    assert (chosen_r > rejected_r).all()
    assert acc.item() == 1.0


def test_dpo_trainer_train_step():
    torch.manual_seed(42)
    vocab = 50
    dim = 32

    # Basit LM modeli
    class SimpleLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.head = nn.Linear(dim, vocab, bias=False)

        def forward(self, ids):
            return self.head(self.embed(ids))

    policy = SimpleLM()
    reference = SimpleLM()
    # Referansı başlangıçta politikayla aynı ağırlıklara getir
    reference.load_state_dict(policy.state_dict())

    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    trainer = DPOTrainer(
        policy_model=policy,
        reference_model=reference,
        optimizer=optimizer,
        beta=0.1,
    )

    batch, seq = 2, 6
    chosen_ids = torch.randint(0, vocab, (batch, seq))
    rejected_ids = torch.randint(0, vocab, (batch, seq))
    chosen_labels = torch.randint(0, vocab, (batch, seq))
    rejected_labels = torch.randint(0, vocab, (batch, seq))

    metrics = trainer.train_step(
        chosen_input_ids=chosen_ids,
        rejected_input_ids=rejected_ids,
        chosen_labels=chosen_labels,
        rejected_labels=rejected_labels,
    )

    assert "loss" in metrics
    assert "chosen_reward" in metrics
    assert "rejected_reward" in metrics
    assert "reward_margin" in metrics
    assert "accuracy" in metrics


def test_dpo_label_smoothing():
    pi_w = torch.tensor([-2.0, -1.0])
    pi_l = torch.tensor([-4.0, -3.0])
    ref_w = torch.tensor([-3.0, -2.0])
    ref_l = torch.tensor([-3.0, -2.0])

    loss, chosen_r, rejected_r, acc = dpo_loss(
        policy_chosen_logps=pi_w,
        policy_rejected_logps=pi_l,
        reference_chosen_logps=ref_w,
        reference_rejected_logps=ref_l,
        beta=0.1,
        label_smoothing=0.1,
    )
    assert loss.item() > 0.0
    assert acc.item() == 1.0
