# Bölüm 20: Uzun Bağlam ve YaRN RoPE Genişletmesi (YaRN: Yet another RoPE extensioN)

> *"Rotary Position Embedding (RoPE) has become the de facto standard for positional encoding in large language models. However, extending its context window beyond the pre-training length has remained challenging. We propose YaRN (Yet another RoPE extensioN), an efficient context window extension method that interpolates RoPE across different frequency bands and applies dynamic temperature scaling, achieving context extensions of up to 128k with minimal fine-tuning and zero degradation in short-context performance."*  
>  
> *"Döner Pozisyonel Kodlama (RoPE), büyük dil modellerinde pozisyonel kodlama için fiili endüstri standardı haline gelmiştir. Ancak bağlam penceresini ön eğitim uzunluğunun ötesine genişletmek uzun süre zorlu bir problem olarak kalmıştır. Biz bu çalışmada; RoPE'u farklı frekans bantları boyunca enterpole eden ve dinamik sıcaklık ölçeklemesi uygulayan YaRN (Yet another RoPE extensioN) yöntemini öneriyoruz. Bu yöntem, minimal ince ayarla 128k'ya varan bağlam uzantılarına ulaşırken kısa bağlam başarımında hiçbir kayıp yaşatmaz."*  
> — **Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole (Nous Research & EleutherAI, ICLR 2024 - *YaRN: Efficient Context Window Extension of Large Language Models*)**

---

## 1. Giriş: Bağlam Uzunluğu Darboğazı ve Enterpolasyon Açmazı

Bir model 2,048 token ile eğitildiğinde, RoPE frekansları bu aralıkta optimize edilir. Çıkarım sırasında 8,192 veya 32,768 token girildiğinde:
- **Doğrudan Ekstrapolasyon (Pure Extrapolation):** Model eğitimde hiç görmediği aşırı yüksek rotasyon açılarıyla karşılaşır; dikkat matrisi patlar ve Perplexity (şaşkınlık) sonsuza fırlar.
- **Lineer Pozisyon Enterpolasyonu (Position Interpolation - PI):** Tüm pozisyonları $s = \frac{L_{\text{target}}}{L_{\text{train}}}$ çarpanıyla sıkıştırır ($m' = \frac{m}{s}$). Ancak bu yaklaşım yüksek frekansları (yerel sözdizimini, komşu kelime mesafelerini) aşırı sıkıştırarak modelin yerel dil kavrayışını bozar.

---

## 2. YaRN'ın Frekans Bandı Ayrışımı (Frequency-Band Interpolation)

RoPE'ta her bir $i$ boyutu farklı bir dalga boyuna ($\lambda_i = 2 \pi \cdot b^{2i/d}$) sahiptir. YaRN dalga boyunu üç farklı banda ayırır:

```text
YÜKSEK FREKANSLAR (Kısa Dalga Boyu: lambda < L_train / beta_fast)
──> SIFIR İNTERPOLASYON (scale = 1.0)
    [Yerel dilbilgisini, bitişik kelimeleri ve noktalama ilişkilerini birebir korur!]

DÜŞÜK FREKANSLAR (Uzun Dalga Boyu: lambda > L_train / beta_slow)
──> TAM İNTERPOLASYON (scale = 1 / s)
    [Uzak mesafeli tokenlar arasındaki açısal taşmayı önler!]

ORTA FREKANSLAR (Geçiş Bölgesi)
──> YUMUŞAK RAMPA ENTERPOLASYONU: scale = (1 - gamma) + gamma * (1 / s)
```

Burada $\gamma(i)$ yumuşak doğrusal geçiş katsayısıdır:

$$\gamma = \frac{\frac{L_{\text{train}}}{\lambda_i} - \beta_{\text{fast}}}{\beta_{\text{slow}} - \beta_{\text{fast}}}$$

---

## 3. Dikkat Entropisi ve Sıcaklık Ölçeklemesi (Attention Temperature Scaling)

Bağlam uzunluğu $s$ katına çıktığında, dikkat matrisindeki bir satırın bakabileceği token sayısı $s$ kat artar. Bu durum Softmax entropisinin kontrolsüzce büyümesine ve dikkat ağırlıklarının gereğinden fazla homojenleşmesine (düzleşmesine) neden olur.

YaRN bu fenomeni nötralize etmek için bir sıcaklık düzeltme faktörü ($t$) uygular:

$$t = 0.1 \ln(s) + 1.0$$

Kosinüs ve sinüs önbellekleri $\sqrt{t}$ katsayısıyla ölçeklenerek dikkat logits varyansı dengelenir.

---

## 4. Karşılaştırmalı Bağlam Genişletme Tablosu

| Yöntem | 16x Bağlamda Perplexity | Kısa Bağlam Başarımı | İnce Ayar İhtiyacı |
| :--- | :---: | :---: | :---: |
| **Orijinal RoPE (Ekstrapolasyon)** | $\infty$ (Çöküş) | Mükemmel | Yok |
| **Lineer PI (Chen et al.)** | Kabul Edilebilir | Bozulma Var (%3-5 düşüş) | Yüksek |
| **NTK-Aware RoPE** | İyi | İyi | Orta |
| **YaRN (Peng et al.)** | **Kusursuz (< 0.1 artış)** | **Sıfır Kayıp** | **Sıfır / Minimal** |

---

## 5. Depomuzdaki Referans YaRN Modülü (`src/yarn.py`)

- `YaRNRotaryEmbedding`: Frekans bantlarını dalga boyuna göre ayıran, $\beta_{\text{fast}}$ ve $\beta_{\text{slow}}$ sınırlarını yöneten ve entropi sıcaklık ölçeklemesi uygulayan modül.

Çalıştırma ve Test:
```bash
python example_alignment_and_peft.py
pytest tests/test_yarn.py -v
```
