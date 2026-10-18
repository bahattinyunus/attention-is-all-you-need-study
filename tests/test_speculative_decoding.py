"""
Spekülatif Kod Çözme (Speculative Decoding) Birim Testleri.
"""

import pytest
import torch
import torch.nn as nn
from src.speculative_decoding import SpeculativeDecoder
from src.decoder_only import DecoderOnlyTransformer


class MockLanguageModel(nn.Module):
    def __init__(self, vocab_size: int = 50, d_model: int = 32):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids):
        h = self.embed(input_ids)
        logits = self.proj(h)
        return logits


def test_speculative_decoding_generation_shape():
    torch.manual_seed(42)
    vocab_size = 50
    target_model = MockLanguageModel(vocab_size=vocab_size, d_model=32)
    draft_model = MockLanguageModel(vocab_size=vocab_size, d_model=32)

    decoder = SpeculativeDecoder(
        target_model=target_model,
        draft_model=draft_model,
        gamma=3,
        temperature=0.0,  # Greedy
    )

    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    max_new_tokens = 10
    out_ids, stats = decoder.generate(prompt, max_new_tokens=max_new_tokens)

    # Üretilen token sayısı prompt + max_new_tokens civarında olmalı
    assert out_ids.size(0) == 1
    assert out_ids.size(1) >= prompt.size(1) + max_new_tokens
    assert stats["tokens_generated"] >= max_new_tokens
    assert 0.0 <= stats["acceptance_rate_percent"] <= 100.0


def test_speculative_decoding_stochastic():
    torch.manual_seed(42)
    vocab_size = 50
    target_model = MockLanguageModel(vocab_size=vocab_size, d_model=32)
    draft_model = MockLanguageModel(vocab_size=vocab_size, d_model=32)

    decoder = SpeculativeDecoder(
        target_model=target_model,
        draft_model=draft_model,
        gamma=2,
        temperature=0.8,
        top_k=10,
    )

    prompt = torch.tensor([[4, 5]], dtype=torch.long)
    out_ids, stats = decoder.generate(prompt, max_new_tokens=6)

    assert out_ids.size(1) >= prompt.size(1) + 6
    assert stats["speculated_tokens"] > 0


def test_speculative_decoding_exact_greedy_agreement():
    torch.manual_seed(42)
    vocab_size = 50
    # Aynı model taslak ve hedef olarak kullanıldığında greedy modda kabul oranı %100 olmalıdır
    shared_model = MockLanguageModel(vocab_size=vocab_size, d_model=32)

    decoder = SpeculativeDecoder(
        target_model=shared_model,
        draft_model=shared_model,
        gamma=3,
        temperature=0.0,
    )

    prompt = torch.tensor([[10, 20]], dtype=torch.long)
    out_ids, stats = decoder.generate(prompt, max_new_tokens=6)

    # Erken token sınırına ulaşma haricinde tüm adaylar kabul edilir
    assert stats["acceptance_rate_percent"] >= 80.0
    assert stats["accepted_tokens"] >= 5

