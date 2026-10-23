# Bölüm 19: Çoklu Token Tahmini (Multi-Token Prediction - MTP)

> *"Large language models are traditionally trained with a next-token prediction objective. In this work, we suggest that training language models to predict multiple future tokens at once results in higher sample efficiency, improves downstream capabilities such as coding and mathematical reasoning, and inherently provides speculative decoding draft tokens for accelerated inference."*  
>  
> *"Büyük dil modelleri geleneksel olarak tekli sonraki token tahmin hedefiyle (next-token prediction) eğitilir. Bu çalışmada; dil modellerini aynı anda birden çok gelecekteki tokenı tahmin edecek şekilde eğitmenin daha yüksek örneklem verimliliği sağladığını, kodlama ve matematiksel akıl yürütme gibi alt yetenekleri keskinleştirdiğini ve hızlandırılmış çıkarım için spekülatif adayları doğası gereği bedelsiz sunduğunu öne sürüyoruz."*  
> — **Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, Gabriel Synnaeve (Meta AI, 2024 - *Better & Faster Large Language Models via Multi-token Prediction*)**

---

## 1. Giriş: Tekil Sonraki Token Tahmininin (NTP) Kısıtları

Transformer modelleri 2017'den bu yana tek bir kayıp fonksiyonuyla eğitilmektedir:

$$\mathcal{L}_{\text{NTP}} = -\sum_{t=1}^T \log P(x_{t+1} \mid x_1, \dots, x_t)$$

Bu yerel açgözlü (greedy) hedef iki temel darboğaz barındırır:
1. **Kısa Vadeli Ufuk (Short Horizon Planning):** Model, yalnızca tek bir sonraki tokenı doğru tahmin etmeye kilitlenir; 4-5 adım sonraki cümlenin veya algoritmanın yapısını önceden zihninde planlama mecburiyeti hissetmez.
2. **Örneklem İsrafı:** Model her ileri geçişte tüm temsilleri üretir ancak yalnızca tek bir token üzerinden denetim (supervision) sinyali alır.

Meta AI ve DeepSeek-V3 modelleri bu darboğazı **Multi-Token Prediction (MTP)** ile kırmıştır.

---

## 2. Mimari Yapı ve Sıralı Başlıklar (Sequential MTP Heads)

$M$ adet gelecekteki tokenı ($x_{t+1}, x_{t+2}, \dots, x_{t+M}$) tahmin etmek için model mimarisi şu şekilde kurgulanır:

```text
GİRDİ: [ x_1, x_2, ..., x_t ]
       ↓
[ Ana Gövde Decoder-Only Transformer ] ──> h_t^(0)
       ├──> [ Paylaşımlı LM Head ] ──────────────────────> Logits^(1) -> t+1 Tahmini
       │
       ├──> [ MTP Başlık 1 ] + Embed(x_t+1) ──> h_t^(1)
       │         └──> [ Paylaşımlı LM Head ] ────────────> Logits^(2) -> t+2 Tahmini
       │
       └──> [ MTP Başlık 2 ] + Embed(x_t+2) ──> h_t^(2)
                 └──> [ Paylaşımlı LM Head ] ────────────> Logits^(3) -> t+3 Tahmini
```

### 2.1 MTP Başlık Mekaniği
$k$. adımdaki MTP modülü:
1. Bir önceki temsil $h_t^{(k-1)}$ ile bir sonraki tokenın gömmesi $e(x_{t+k})$ vektörlerini birleştirir:
   $$u_t^{(k)} = W_M [h_t^{(k-1)} \, ; \, e(x_{t+k})]$$
2. Normalizasyon ve bir Transformer bloğundan geçirir:
   $$h_t^{(k)} = \text{DecoderBlock}_k(\text{RMSNorm}(u_t^{(k)}))$$
3. Orijinal modelin paylaşımlı kelime projeksiyonu (LM Head) ile $t+k+1$. token logitlerini üretir:
   $$\text{Logits}_t^{(k+1)} = W_{\text{LM}} \text{RMSNorm}(h_t^{(k)})$$

---

## 3. Ağırlıklı Çoklu Kayıp Fonksiyonu

Model, $M$ adet başlığın kayıplarının ağırlıklı toplamı ile eğitilir:

$$\mathcal{L}_{\text{MTP}} = \lambda_0 \mathcal{L}_{\text{NTP}} + \sum_{k=1}^{M-1} \lambda_k \mathcal{L}_k$$

Burada $\mathcal{L}_k$ $k+1$. gelecekteki tokenın çapraz entropi kaybıdır:

$$\mathcal{L}_k = -\sum_{t=1}^{T-k} \log P\left(x_{t+k+1} \mid x_{\le t}, x_{t+1}, \dots, x_{t+k}\right)$$

---

## 4. Spekülatif Çıkarım (Speculative Decoding) ile Kusursuz Sinerji

MTP ile eğitilmiş bir model, çıkarım sırasında **ikinci bir taslak (draft) modele ihtiyaç duymaz**:
- Tek bir ileri geçişte hem $x_{t+1}$ hem de $x_{t+2}, \dots, x_{t+M}$ adayları aynı anda elde edilir.
- Bu adaylar hemen ardındaki adımda tek bir forward ile spekülatif olarak doğrulanır.
- Böylece çıkarım hızı **hiçbir ek bellek tüketimi olmaksızın 2 kata kadar artar**!

---

## 5. Depomuzdaki Referans MTP Modülü (`src/mtp.py`)

- `MTPPredictionHead`: Boyut projeksiyonu, RMSNorm ve Transformer bloğuyla ardışıl MTP temsili üreten katman.
- `MultiTokenPredictionModel`: Taban Decoder-Only LLM üzerine $M$ adet tahmin başlığı ekleyen, eğitimde Teacher-Forcing, çıkarımda ise oto-regresif aday üreten uçtan uca mimari.

Çalıştırma ve Test:
```bash
python example_alignment_and_peft.py
pytest tests/test_mtp.py -v
```
