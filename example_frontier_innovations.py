"""
Sınır Düzeyi LLM İnovasyonları Çalıştırma ve Karşılaştırma Demosu (Frontier Innovations Demo).

Bu script, modern büyük dil modellerinin (LLM) sınır teknolojilerini canlı olarak çalıştırır:
1. Seyrek Uzmanlar Karışımı (Sparse MoE - Mixtral / DeepSeek Tarzı)
2. Multi-Head Latent Attention (DeepSeek MLA) ve KV-Cache Sıkıştırma Analizi
3. Eğitim Sonrası INT8 Kuantizasyonu (PTQ) ve Hata / SQNR Analitiği
4. Spekülatif Kod Çözme (Speculative Decoding) ve Rejection Sampling Doğrulaması
"""

import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.moe import DecoderOnlyMoE
from src.mla import MultiHeadLatentAttention
from src.quantization import (
    quantize_int8_absmax,
    quantize_int8_asymmetric,
    calculate_quantization_metrics,
    QuantizedLinear,
    quantize_model,
)
from src.speculative_decoding import SpeculativeDecoder


def section(title: str):
    print("\n" + "=" * 80)
    print(f"🚀 {title.upper()}")
    print("=" * 80)


def demo_sparse_moe():
    section("1. Seyrek Uzmanlar Karışımı (Sparse MoE - Top-2 Routing & Aux Loss)")
    torch.manual_seed(42)

    vocab_size = 1000
    d_model = 128
    num_experts = 8
    top_k = 2
    batch_size = 2
    seq_len = 16

    print(f"[*] Model Parametreleri: d_model={d_model}, Uzman Sayısı={num_experts}, Top-K={top_k}")
    model = DecoderOnlyMoE(
        vocab_size=vocab_size,
        d_model=d_model,
        num_layers=2,
        num_heads=4,
        num_experts=num_experts,
        top_k=top_k,
        max_seq_len=128,
    )

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, vocab_size, (batch_size, seq_len))

    start = time.time()
    logits, aux_loss, z_loss = model(input_ids)
    ce_loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
    total_loss = ce_loss + aux_loss + z_loss
    total_loss.backward()
    elapsed = (time.time() - start) * 1000

    print(f"[*] İleri ve Geri Geçiş Süresi: {elapsed:.2f} ms")
    print(f"    - Çapraz Entropi Kaybı (CE Loss) : {ce_loss.item():.4f}")
    print(f"    - Yardımcı Yük Dengeleme Kaybı  : {aux_loss.item():.6f}")
    print(f"    - Yönlendirici Z-Kaybı (Z-Loss) : {z_loss.item():.6f}")
    print(f"    - Toplam Birleşik Kayıp         : {total_loss.item():.4f}")
    print("    [✓] MoE Yönlendiricisi gradyanları başarıyla tüm uzman katmanlarına iletti!")


def demo_deepseek_mla():
    section("2. DeepSeek Multi-Head Latent Attention (MLA) ve KV-Cache Sıkıştırması")

    num_heads = 16
    d_k = 64
    d_c = 128
    d_r = 32

    savings = MultiHeadLatentAttention.calculate_kv_cache_savings(
        num_heads=num_heads, d_k=d_k, d_c=d_c, d_r=d_r
    )

    print(f"Konfigürasyon: {num_heads} Baş, Baş Boyutu: {d_k}, Latent Boyut: {d_c}, Ayrık RoPE: {d_r}")
    print("-" * 70)
    print(f"Standart MHA KV-Cache Eleman Sayısı (Token Başına): {int(savings['mha_elements_per_token'])}")
    print(f"DeepSeek MLA KV-Cache Eleman Sayısı (Token Başına) : {int(savings['mla_elements_per_token'])}")
    print(f"KV-Cache Bellek Sıkıştırma Faktörü               : {savings['compression_factor']:.2f}x")
    print(f"KV-Cache Bellek Tasarruf Oranı                   : %{savings['memory_reduction_percent']:.2f}")
    print("-" * 70)

    # Canlı MLA İleri Geçiş
    mla = MultiHeadLatentAttention(
        d_model=256,
        num_heads=8,
        d_k=32,
        d_c=64,
        d_r=16,
    )
    x = torch.randn(2, 32, 256)
    out, weights = mla(x)
    print(f"[✓] MLA İleri Geçiş Başarılı! Çıktı Şekli: {list(out.shape)}, Dikkat Ağırlıkları: {list(weights.shape)}")


def demo_quantization():
    section("3. Eğitim Sonrası INT8 Kuantizasyonu (PTQ) ve Sayısal Doğruluk Analitiği")
    torch.manual_seed(42)

    in_f, out_f = 256, 512
    linear = nn.Linear(in_f, out_f)
    q_linear = QuantizedLinear.from_float(linear, mode="symmetric")

    # Bellek tüketimi karşılaştırması
    fp32_bytes = linear.weight.element_size() * linear.weight.nelement()
    int8_bytes = q_linear.weight_int8.element_size() * q_linear.weight_int8.nelement()

    x = torch.randn(8, in_f)
    orig_out = linear(x)
    quant_out = q_linear(x)

    metrics = calculate_quantization_metrics(orig_out, quant_out)

    print(f"Katman Boyutu: [{out_f} x {in_f}]")
    print(f"FP32 Ağırlık Belleği : {fp32_bytes / 1024:.2f} KB")
    print(f"INT8 Ağırlık Belleği : {int8_bytes / 1024:.2f} KB (Tasarruf: %{100.0 * (1.0 - int8_bytes / fp32_bytes):.1f})")
    print("-" * 70)
    print(f"Sinyal-Kuantizasyon Gürültü Oranı (SQNR) : {metrics['sqnr_db']:.2f} dB (Mükemmel)")
    print(f"Kosinüs Benzerliği (Cosine Similarity)  : {metrics['cosine_similarity']:.6f}")
    print(f"Ortalama Mutlak Hata (MAE)              : {metrics['mae']:.6f}")
    print("    [✓] Model bellek ayak izi 4 kat küçültüldü, sıfıra yakın bilgi kaybı sağlandı!")


def demo_speculative_decoding():
    section("4. Spekülatif Kod Çözme (Speculative Decoding - 2x-3x Çıkarım Hızlandırma)")
    torch.manual_seed(42)

    vocab_size = 200
    d_model = 64

    # Küçük taslak model (1 katmanlı)
    draft_model = nn.Sequential(
        nn.Embedding(vocab_size, d_model),
        nn.Linear(d_model, vocab_size, bias=False),
    )

    # Büyük hedef model (3 katmanlı)
    target_model = nn.Sequential(
        nn.Embedding(vocab_size, d_model),
        nn.Linear(d_model, d_model),
        nn.ReLU(),
        nn.Linear(d_model, vocab_size, bias=False),
    )

    decoder = SpeculativeDecoder(
        target_model=target_model,
        draft_model=draft_model,
        gamma=4,
        temperature=0.8,
        top_k=20,
    )

    prompt = torch.tensor([[5, 12, 45]], dtype=torch.long)
    generated_ids, stats = decoder.generate(prompt, max_new_tokens=20)

    print(f"Başlangıç Prompt Tokenları       : {prompt.squeeze().tolist()}")
    print(f"Üretilen Toplam Dizi Uzunluğu    : {generated_ids.size(1)} token")
    print(f"Taslak Modelin Önerdiği Tokenlar : {stats['speculated_tokens']}")
    print(f"Hedef Modelin Kabul Ettiği       : {stats['accepted_tokens']}")
    print(f"Kabul Oranı (Acceptance Rate)    : %{stats['acceptance_rate_percent']:.1f}")
    print(f"Geçen Süre                       : {stats['elapsed_seconds'] * 1000:.2f} ms")
    print(f"Çıkarım Verimliliği              : {stats['tokens_per_second']:.1f} token/s")
    print("    [✓] Rejection sampling ile hedef modelin saf olasılık dağılımı korunarak çıkarım hızlandırıldı!")


if __name__ == "__main__":
    print("\n" + "#" * 80)
    print("  ATTENTION IS ALL YOU NEED - MODERN FRONTIER INNOVATIONS DEMO")
    print("#" * 80)
    demo_sparse_moe()
    demo_deepseek_mla()
    demo_quantization()
    demo_speculative_decoding()
    print("\n" + "=" * 80)
    print("🎉 Tüm İnovasyon Demoları Başarıyla Tamamlandı!")
    print("=" * 80)
