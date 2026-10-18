# Bölüm 15: Eğitim Sonrası Kuantizasyon ve Model Sıkıştırma (PTQ: INT8 & FP8)

> *"Deep neural networks are typically trained using 32-bit floating-point (FP32) or 16-bit brain floating-point (BF16) arithmetic. However, inference with large language models is predominantly memory-bandwidth bounded. Post-Training Quantization (PTQ) compresses parameters down to 8-bit integers (INT8) or 8-bit floating-point (FP8), reducing memory footprint by up to 4x and dramatically accelerating matrix multiplication throughput with negligible accuracy degradation."*  
>  
> *"Derin yapay sinir ağları geleneksel olarak 32-bit kayan nokta (FP32) veya 16-bit beyin kayan nokta (BF16) aritmetiğiyle eğitilir. Ancak büyük dil modelleriyle çıkarım yapmak ağırlıklı olarak bellek bant genişliğine bağlıdır. Eğitim Sonrası Kuantizasyon (PTQ); parametreleri 8-bit tam sayılara (INT8) veya 8-bit kayan noktalara (FP8) indirgeyerek bellek ayak izini 4 kata kadar küçültür ve ihmal edilebilir bir doğruluk kaybıyla matris çarpım verimliliğini devasa oranda hızlandırır."*  
> — **Dettmers vd. (LLM.int8(), 2022) & Micikevicius vd. (FP8 Formats for Deep Learning, 2022)**

---

## 1. Giriş: Model Ölçeklenmesi ve Donanım Gerçekliği

70 Milyar parametreli bir model (LLaMA-3 70B):
- **FP32 formatında:** $70 \times 4 \text{ GB} = \mathbf{280 \text{ GB}}$ VRAM gerektirir.
- **BF16 formatında:** $70 \times 2 \text{ GB} = \mathbf{140 \text{ GB}}$ VRAM gerektirir.
- **INT8 formatında:** $70 \times 1 \text{ GB} = \mathbf{70 \text{ GB}}$ VRAM gerektirir (Tek bir 80GB A100/H100'e sığar!).

Kuantizasyon, modeli yeniden eğitmeye ihtiyaç duymadan (Post-Training) bu devasa bellek tasarrufunu elde etmenin en etkili yoludur.

---

## 2. Simetrik INT8 AbsMax Kuantizasyonu

Simetrik kuantizasyon, veri dağılımının sıfır etrafında simetrik olduğunu varsayar (Transformer ağırlık matrisleri için idealdir).

### Matematiksel Formülasyon
Verilen bir $W \in \mathbb{R}^{M \times N}$ ağırlık matrisi için:

1. **Ölçekleme Faktörü (Scale Factor):**
   $$s = \frac{127.0}{\max(|W|) + \epsilon}$$
2. **Kuantize Tam Sayı (Quantized Integer):**
   $$q = \text{clamp}\left(\lfloor W \cdot s \rceil, -128, 127\right) \in \text{int8}$$
3. **Geri Kuantizasyon (Dequantization):**
   $$\hat{W} = \frac{q}{s} \in \text{float32}$$

---

## 3. Asimetrik INT8 Sıfır Noktası Kuantizasyonu (Zero-Point / Min-Max)

Aktivasyon fonksiyonları sonrasındaki tensörler (örneğin ReLU, GELU, SiLU) negatif değer almaz veya tek tarafa kayıktır. Bu durumlarda simetrik yaklaşım aralığın yarısını boşa harcar. Asimetrik kuantizasyon bir sıfır noktası ($z$) kaydırması ekler:

### Matematiksel Formülasyon
1. **Ölçek:**
   $$s = \frac{255.0}{\max(W) - \min(W) + \epsilon}$$
2. **Sıfır Noktası (Zero-Point):**
   $$z = \text{clamp}\left(\lfloor -\min(W) \cdot s \rceil - 128, -128, 127\right)$$
3. **Kuantize Tensör:**
   $$q = \text{clamp}\left(\lfloor W \cdot s \rceil + z, -128, 127\right)$$
4. **Geri Kuantizasyon:**
   $$\hat{W} = \frac{q - z}{s}$$

---

## 4. FP8 Formatları: E4M3 vs E5M2

Nvidia Hopper (H100) ve Blackwell (B200) mimarileriyle birlikte donanımsal FP8 tensör çekirdekleri (Tensor Cores) standart hale gelmiştir. IEEE 8-bit kayan nokta iki ana varyanta ayrılır:

```text
FP8 E4M3: [ 1 İşaret Biti | 4 Üs (Exponent) Biti | 3 Mantis Biti ]
Maksimum Değer: ~448.0 | Yüksek Hassasiyet | İleri Geçiş ve Ağırlık Saklama için İdeal

FP8 E5M2: [ 1 İşaret Biti | 5 Üs (Exponent) Biti | 2 Mantis Biti ]
Maksimum Değer: ~57,344.0 | Geniş Dinamik Aralık | Gradyanlar ve Geri Yayılım için İdeal
```

---

## 5. Kuantizasyon Doğruluk Metrikleri ve SQNR

Kuantizasyon kalitesini belirlemek için yalnızca MSE yeterli değildir. Sinyal gücünün kuantizasyon gürültüsüne oranını desibel (dB) cinsinden ölçen **SQNR (Signal-to-Quantization-Noise Ratio)** kullanılır:

$$\text{SQNR (dB)} = 10 \cdot \log_{10}\left(\frac{\mathbb{E}[W^2]}{\mathbb{E}[(W - \hat{W})^2]}\right)$$

| SQNR Değeri | Kalite Seviyesi | Çıkarım Doğruluğu Etkisi |
| :---: | :---: | :--- |
| **> 40 dB** | Mükemmel (Near-lossless) | Model çıktılarında sıfıra yakın fark (< %0.1 perplexity değişimi) |
| **30 - 40 dB** | Çok İyi | Küçük ölçekli görevlerde fark edilmez |
| **< 25 dB** | Zayıf | Üretilen metin kalitesinde bozulmalar başlar |

---

## 6. Depomuzdaki Referans Uygulama (`src/quantization.py`)

- `quantize_int8_absmax` & `quantize_int8_asymmetric`: Fonksiyonel tensör dönüştürücüleri.
- `simulate_fp8_e4m3`: FP8 donanım davranışını simüle eden emülatör.
- `QuantizedLinear`: Ağırlıkları 1 baytlık `torch.int8` olarak saklayıp dinamik ölçekle matris çarpımı yapan optimize katman.
- `quantize_model`: Herhangi bir PyTorch Transformer modelini tek satırda INT8 modeline dönüştüren yardımcı araç.
- `calculate_quantization_metrics`: MSE, MAE, Kosinüs Benzerliği ve SQNR raporlayıcı.

Çalıştırma ve Test:
```bash
python example_frontier_innovations.py
pytest tests/test_quantization.py -v
```
