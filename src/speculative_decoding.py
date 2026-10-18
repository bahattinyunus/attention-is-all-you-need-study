"""
Spekülatif Örnekleme ve Çıkarım Hızlandırma Motoru (Speculative Decoding Engine).

Bu modül, büyük dil modellerinin (LLM) bellek bant genişliği darboğazını aşarak
çıkarım hızını 2x - 3x kat artıran Spekülatif Kod Çözme (Speculative Decoding - Leviathan et al., 2023)
algoritmasını uygular.

Matematiksel Prensip:
1. Küçük ve son derece hızlı bir taslak model (draft model), gamma adet adayı otoregresif olarak önerir.
2. Büyük ve yetenekli hedef model (target model), tüm bu adayları tek bir ileri geçişte (O(1)) paralel doğrular.
3. Reddetmeli Örnekleme (Rejection Sampling):
   Eğer r ~ U(0, 1) < min(1, P_target(x) / P_draft(x)) ise aday token KABUL edilir.
   Aksi halde aday REDDEDİLİR ve norm(max(0, P_target - P_draft)) dağılımından yeni bir token örneklenerek döngü sonlanır.
4. Teorem: Üretilen metin dağılımı, hedef modelin saf dağılımıyla BİREBİR AYNI kalır (Kayıpsız Hızlandırma!).
"""

import math
import time
from typing import Optional, List, Tuple, Dict, Any, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from .generation import apply_sampling_filters


class SpeculativeDecoder:
    """
    Spekülatif Kod Çözme Yöneticisi (Speculative Decoding Orchestrator).

    Args:
        target_model (nn.Module): Doğrulamayı yapan büyük hedef model.
        draft_model (nn.Module): Hızlı token adayları üreten küçük taslak model.
        gamma (int): Taslak modelin her adımda önerdiği token sayısı (k-lookahead).
        temperature (float): Örnekleme sıcaklığı.
        top_k (int): Top-k filtreleme.
        top_p (float): Top-p filtreleme.
    """

    def __init__(
        self,
        target_model: nn.Module,
        draft_model: nn.Module,
        gamma: int = 4,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> None:
        self.target_model = target_model
        self.draft_model = draft_model
        self.gamma = max(1, gamma)
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

        # İstatistikler
        self.total_speculated_tokens = 0
        self.total_accepted_tokens = 0

    def _sample_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Logitlerden sıcaklık ve filtrelere göre token örnekler."""
        if self.temperature == 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)
        filtered = apply_sampling_filters(
            logits, temperature=self.temperature, top_k=self.top_k, top_p=self.top_p
        )
        probs = F.softmax(filtered, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    def _get_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Logitleri filtrelenmiş olasılık dağılımına dönüştürür."""
        if self.temperature == 0.0:
            probs = torch.zeros_like(logits)
            probs.scatter_(-1, torch.argmax(logits, dim=-1, keepdim=True), 1.0)
            return probs
        filtered = apply_sampling_filters(
            logits, temperature=self.temperature, top_k=self.top_k, top_p=self.top_p
        )
        return F.softmax(filtered, dim=-1)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 50,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Spekülatif kod çözme algoritmasıyla otoregresif metin üretir.

        Args:
            prompt_ids: [1, Seq_Len] başlangıç girdi tokenları
            max_new_tokens: Üretilecek maksimum yeni token sayısı
            eos_token_id: Cümle sonu belirteci

        Returns:
            generated_ids: [1, Total_Len]
            stats: Performans ve kabul oranı istatistikleri
        """
        self.target_model.eval()
        self.draft_model.eval()

        device = prompt_ids.device
        current_ids = prompt_ids.clone()
        tokens_generated = 0
        start_time = time.time()

        round_count = 0
        accepted_count = 0
        speculated_count = 0

        while tokens_generated < max_new_tokens:
            round_count += 1
            cur_len = current_ids.size(1)

            # 1. Taslak model gamma adet token önerir (Draft Proposals)
            draft_ids = current_ids.clone()
            draft_probs_list = []
            proposed_tokens = []

            for _ in range(self.gamma):
                out = self.draft_model(draft_ids)
                logits = out[0] if isinstance(out, tuple) else out
                next_token_logits = logits[:, -1, :]
                probs = self._get_probs(next_token_logits)
                next_tok = self._sample_from_logits(next_token_logits)

                draft_probs_list.append(probs)
                proposed_tokens.append(next_tok)
                draft_ids = torch.cat([draft_ids, next_tok], dim=1)

            speculated_count += self.gamma

            # 2. Hedef model tüm adayları TEK bir ileri geçişte (paralel) değerlendirir
            target_out = self.target_model(draft_ids)
            target_logits = target_out[0] if isinstance(target_out, tuple) else target_out
            # Hedef modelin aday tokenlar için logitleri
            # cur_len - 1 pozisyonundan başlayarak gamma + 1 adet tahmin içerir
            target_probs_seq = self._get_probs(target_logits[:, cur_len - 1 :, :])

            # 3. Reddetmeli Örnekleme Doğrulaması (Rejection Sampling)
            n_accepted = 0
            for i in range(self.gamma):
                tok_id = proposed_tokens[i].item()
                p = target_probs_seq[0, i, tok_id].item()
                q = draft_probs_list[i][0, tok_id].item()

                accept = False
                if self.temperature == 0.0:
                    target_greedy = torch.argmax(target_probs_seq[0, i]).item()
                    accept = (target_greedy == tok_id)
                else:
                    ratio = p / max(q, 1e-12)
                    r = torch.rand(1, device=device).item()
                    accept = (r < min(1.0, ratio))

                if accept:
                    current_ids = torch.cat([current_ids, proposed_tokens[i]], dim=1)
                    n_accepted += 1
                    tokens_generated += 1
                    if eos_token_id is not None and tok_id == eos_token_id:
                        break
                    if tokens_generated >= max_new_tokens:
                        break
                else:
                    # Reddedildi: Dağılım farkından yeni token örnekle
                    p_vec = target_probs_seq[0, i]
                    q_vec = draft_probs_list[i][0]
                    diff = torch.clamp(p_vec - q_vec, min=0.0)
                    sum_diff = torch.sum(diff)
                    if sum_diff > 0:
                        resample_probs = diff / sum_diff
                        new_tok = torch.multinomial(resample_probs.unsqueeze(0), num_samples=1)
                    else:
                        new_tok = self._sample_from_logits(target_logits[:, cur_len - 1 + i, :])

                    current_ids = torch.cat([current_ids, new_tok], dim=1)
                    tokens_generated += 1
                    break

            accepted_count += n_accepted

            # Eğer tüm gamma token kabul edildiyse ve limit dolmadıysa, hedef modelin gamma+1. tahminini al
            if n_accepted == self.gamma and tokens_generated < max_new_tokens:
                bonus_tok = self._sample_from_logits(target_logits[:, cur_len - 1 + self.gamma, :])
                current_ids = torch.cat([current_ids, bonus_tok], dim=1)
                tokens_generated += 1

            if eos_token_id is not None and current_ids[0, -1].item() == eos_token_id:
                break

        elapsed = time.time() - start_time
        acceptance_rate = (accepted_count / max(1, speculated_count)) * 100.0

        stats = {
            "elapsed_seconds": elapsed,
            "tokens_generated": tokens_generated,
            "tokens_per_second": tokens_generated / max(1e-4, elapsed),
            "total_rounds": round_count,
            "speculated_tokens": speculated_count,
            "accepted_tokens": accepted_count,
            "acceptance_rate_percent": acceptance_rate,
        }

        return current_ids, stats
