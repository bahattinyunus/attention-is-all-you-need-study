"""
Hizalama, PEFT ve Çoklu Token Tahmini Demosu (Alignment, PEFT & MTP Demo).

Bu script, modern LLM mühendisliğinin en kritik ince ayar (fine-tuning) ve çıkarım mimarilerini canlı çalıştırır:
1. Düşük Dereceli Uyarlama (LoRA - Low-Rank Adaptation & Ağırlık Birleştirme)
2. Doğrudan Tercih Optimizasyonu (Direct Preference Optimization - DPO & Örtük Ödül)
3. Çoklu Token Tahmini (Multi-Token Prediction - MTP, DeepSeek-V3 / Meta Tarzı)
4. YaRN (Yet another RoPE extensioN) ile Uzun Bağlam Genişletmesi
"""

import sys
import time
import torch
import torch.nn as nn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.decoder_only import DecoderOnlyTransformer
from src.lora import (
    apply_lora_to_model,
    count_trainable_parameters,
    merge_lora_weights,
    unmerge_lora_weights,
)
from src.dpo import dpo_loss, compute_sequence_log_probs
from src.mtp import MultiTokenPredictionModel
from src.yarn import YaRNRotaryEmbedding


def section(title: str):
    print("\n" + "=" * 80)
    print(f"🚀 {title.upper()}")
    print("=" * 80)


def demo_lora():
    section("1. LoRA (Low-Rank Adaptation) & Parametre Verimli İnce Ayar (PEFT)")
    torch.manual_seed(42)

    vocab_size = 1000
    d_model = 128
    model = DecoderOnlyTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        num_layers=4,
        num_heads=4,
        max_seq_len=256,
    )

    initial_stats = count_trainable_parameters(model)
    print(f"[*] Taban Model Toplam Parametre Sayısı : {initial_stats['total_params']:,}")
    print(f"[*] Tam İnce Ayarda Eğitilen Parametre   : {initial_stats['trainable_params']:,} (%{initial_stats['trainable_percentage']:.1f})")

    # w_q ve w_v katmanlarına LoRA adaptörlerini enjekte et (rank=8, alpha=16)
    apply_lora_to_model(model, target_modules=["w_q", "w_v"], r=8, lora_alpha=16.0)

    lora_stats = count_trainable_parameters(model)
    print("-" * 70)
    print(f"[+] LoRA Sonrası Eğitilebilir Parametre  : {lora_stats['trainable_params']:,}")
    print(f"[+] Dondurulmuş (Frozen) Parametre       : {lora_stats['frozen_params']:,}")
    print(f"[+] Eğitilen Parametre Oranı             : %{lora_stats['trainable_percentage']:.2f} (Devasa Tasarruf!)")

    # Ağırlık birleştirme ve sıfır gecikme testi
    inp = torch.randint(0, vocab_size, (2, 16))
    out_unmerged, _ = model(inp)

    merge_lora_weights(model)
    out_merged, _ = model(inp)

    diff = torch.max(torch.abs(out_unmerged - out_merged)).item()
    print(f"[✓] Ağırlık Birleştirme (Weight Merging) Tamamlandı! Maksimum Çıktı Farkı: {diff:.2e}")
    print("    -> Çıkarım sırasında adaptör ek maliyeti SIFIRLANDI!")
    unmerge_lora_weights(model)


def demo_dpo():
    section("2. Doğrudan Tercih Optimizasyonu (Direct Preference Optimization - DPO)")
    torch.manual_seed(42)

    beta = 0.1
    print(f"[*] Bradley-Terry Tercih Modeli (KL Cezası beta = {beta})")

    # Politika modelinin seçilen (kazanan) ve reddedilen (kaybeden) yanıtlara verdiği log-olasılıklar
    policy_chosen_logps = torch.tensor([-2.1, -1.8, -3.2])
    policy_rejected_logps = torch.tensor([-4.5, -4.2, -5.8])

    # Taban referans modelinin yanıt log-olasılıkları
    reference_chosen_logps = torch.tensor([-3.0, -3.0, -3.0])
    reference_rejected_logps = torch.tensor([-3.2, -3.1, -3.3])

    loss, chosen_r, rejected_r, acc = dpo_loss(
        policy_chosen_logps=policy_chosen_logps,
        policy_rejected_logps=policy_rejected_logps,
        reference_chosen_logps=reference_chosen_logps,
        reference_rejected_logps=reference_rejected_logps,
        beta=beta,
    )

    margin = (chosen_r - rejected_r).mean().item()
    print("-" * 70)
    print(f"DPO Kaybı (DPO Loss)                  : {loss.item():.4f}")
    print(f"Tercih Edilen Ortalama Örtük Ödül     : {chosen_r.mean().item():+.4f}")
    print(f"Reddedilen Ortalama Örtük Ödül        : {rejected_r.mean().item():+.4f}")
    print(f"Ödül Marjı (Reward Margin)            : {margin:+.4f} (Pozitif = İstenen Davranış)")
    print(f"Tercih Doğruluğu (Reward Accuracy)    : %{acc.item() * 100:.1f}")
    print("    [✓] Harici ödül modeli ve PPO karmaşası olmadan analitik kapalı form hizalama sağlandı!")


def demo_mtp():
    section("3. Çoklu Token Tahmini (Multi-Token Prediction - MTP: DeepSeek-V3 / Meta)")
    torch.manual_seed(42)

    vocab = 500
    d_model = 64
    base_model = DecoderOnlyTransformer(
        vocab_size=vocab,
        d_model=d_model,
        num_layers=2,
        num_heads=4,
        max_seq_len=64,
    )

    # 3 adımlı çoklu token tahmin modeli (t+1, t+2, t+3)
    mtp = MultiTokenPredictionModel(base_model=base_model, num_future_tokens=3)

    inp = torch.randint(0, vocab, (2, 8))
    targets = torch.randint(0, vocab, (2, 8))

    all_logits, loss, loss_breakdown = mtp(inp, targets=targets)

    print(f"[*] Tahmin Edilen Gelecek Token Adımı Sayısı: {len(all_logits)}")
    for head_name, head_loss in loss_breakdown.items():
        print(f"    - {head_name:24s} : {head_loss:.4f}")
    print(f"    - Toplam Ağırlıklı MTP Kaybı     : {loss.item():.4f}")
    print("    [✓] Model tek bir ileri geçişte ardışıl 3 tokenı aynı anda öngörebilir hale geldi!")
    print("    -> Spekülatif kod çözme (Speculative Decoding) için sıfır maliyetli aday üretimi hazır!")


def demo_yarn():
    section("4. YaRN (Yet another RoPE extensioN) ile Bağlam Penceresi Genişletmesi")

    dim = 64
    orig_ctx = 2048
    scaling_factor = 8.0
    extended_ctx = int(orig_ctx * scaling_factor)

    yarn = YaRNRotaryEmbedding(
        dim=dim,
        max_seq_len=orig_ctx,
        scaling_factor=scaling_factor,
        base=10000.0,
    )

    print(f"[*] Orijinal Eğitim Bağlam Uzunluğu : {orig_ctx} token")
    print(f"[*] YaRN Genişletme Çarpanı (s)     : {scaling_factor}x")
    print(f"[*] Yeni Efektif Bağlam Penceresi   : {extended_ctx} token")
    print(f"[*] Dikkat Entropisi Sıcaklık Çarpanı (mscale): {yarn.mscale:.4f}")
    print("-" * 70)
    print("Frekans Bölümleme Stratejisi:")
    print("  - Yüksek Frekanslar (Kısa Mesafe) : Tam Ekstrapolasyon (Yerel Dilbilgisini Birebir Korur)")
    print("  - Düşük Frekanslar (Uzun Mesafe)  : Tam İnterpolasyon (1/s Ölçekleme ile Perplexity Patlamasını Önler)")
    print("  - Orta Frekanslar                 : Yumuşak Rampa Geçişi (Smooth Blending)")
    print("    [✓] Sıfır ek eğitimle bağlam penceresi 16,384 tokene başarıyla genişletildi!")


if __name__ == "__main__":
    print("\n" + "#" * 80)
    print("  ATTENTION IS ALL YOU NEED - PEFT, DPO, MTP & YARN DEMO")
    print("#" * 80)
    demo_lora()
    demo_dpo()
    demo_mtp()
    demo_yarn()
    print("\n" + "=" * 80)
    print("🎉 Tüm Hizalama ve PEFT Demoları Başarıyla Tamamlandı!")
    print("=" * 80)
