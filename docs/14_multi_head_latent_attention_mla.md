# Bölüm 14: Çok Başlı Gizli Dikkat (Multi-Head Latent Attention - DeepSeek MLA)

> *"The KV cache bottleneck has become the primary limitation for large language model serving with long contexts. While MQA and GQA reduce the KV cache size by reducing the number of key-value heads, they inevitably sacrifice model expressiveness. DeepSeek-V2 and V3 introduce Multi-Head Latent Attention (MLA), which compresses the KV cache into a low-dimensional latent space through low-rank joint compression, achieving superior performance to standard MHA with significantly less KV cache than GQA."*  
>  
> *"KV-Önbellek (KV-Cache) darboğazı, uzun bağlamlı büyük dil modellerinin sunumunda en temel kısıt haline gelmiştir. MQA ve GQA anahtar-değer başı sayısını azaltarak önbellek boyutunu küçültse de, modelin temsil kapasitesinden kaçınılmaz olarak ödün verirler. DeepSeek-V2 ve V3; düşük dereceli ortak sıkıştırma yoluyla KV önbelleğini düşük boyutlu bir gizli uzaya indirgeyen ve GQA'dan çok daha az önbellekle standart MHA'dan bile üstün başarım sergileyen Multi-Head Latent Attention (MLA) mimarisini önerir."*  
> — **DeepSeek-AI Ekibi (DeepSeek-V2 / V3 Technical Report, 2024)**

---

## 1. Giriş: LLM Çıkarımında Hafıza Bant Genişliği ve KV-Cache Krizleri

Büyük dil modellerinde metin üretimi (generation) adım adım gerçekleştiği için donanım hesaplama gücü (TFLOPs) değil, **GPU Yüksek Bant Genişlikli Bellek (HBM) erişim hızı** darboğaz oluşturur (**Memory-Bound Operation**).

Geleneksel Çok Başlı Dikkate (MHA) sahip bir modelde katman başına bir token için saklanması gereken KV-Cache boyutu:

$$\text{Cache}_{\text{MHA}} = 2 \times n_h \times d_h \times \text{Bytes}$$

Örnek olarak 128 katmanlı, 128 başlı ve baş boyutu 128 olan bir modelde 32K tokenlık tek bir istek için:
$$128 \text{ katman} \times 2 \times 128 \text{ baş} \times 128 \times 32{,}768 \times 2 \text{ bayt (BF16)} \approx \mathbf{274 \text{ GB VRAM}}!$$

Tek bir kullanıcının bağlamı 3 adet H100 GPU'nun tamamını tüketmektedir!

---

## 2. MHA, MQA, GQA ve MLA Evrim Ağacı

```text
1. MHA (Vaswani et al., 2017)
   Q: [H Baş] ── K: [H Baş] ── V: [H Baş]
   [Tam Temsil Gücü, Devasa KV-Cache: 2 * H * d_h]

2. MQA (Shazeer, 2019)
   Q: [H Baş] ── K: [1 Baş] ── V: [1 Baş]
   [Minimal KV-Cache, Temsil Kapasitesinde Belirgin Düşüş]

3. GQA (Ainslie et al., 2023 - LLaMA-2/3)
   Q: [H Baş] ── K: [G Baş] ── V: [G Baş]  (G = H / 8)
   [Dengeli Uzlaşma, ancak hala H_kv baş katsayısına bağımlı]

4. DeepSeek MLA (DeepSeek-AI, 2024)
   Q: [H Baş] ── Sıkıştırılmış Gizli Vektör c_t^{KV} + Ayrık RoPE k_t^R
   [MHA'dan Güçlü Temsil, GQA'dan %80-90 Daha Küçük KV-Cache!]
```

---

## 3. MLA Matematiksel Çekirdeği

MLA iki temel yapı taşı üzerine inşa edilmiştir:
1. **Düşük Dereceli Ortak KV Sıkıştırması (Low-Rank Joint Compression)**
2. **Ayrık Döner Pozisyonel Kodlama (Decoupled RoPE)**

### 3.1 Düşük Dereceli KV Sıkıştırması
Girdi tensörü $x_t \in \mathbb{R}^{d_{model}}$, düşük boyutlu bir gizli uzaya ($d_c \ll n_h \cdot d_h$) izdüşürülür:

$$c_t^{KV} = W^{DKV} x_t, \quad W^{DKV} \in \mathbb{R}^{d_c \times d_{model}}$$

Anahtar ($k_t^C$) ve Değer ($v_t^C$) tensörleri bu sıkıştırılmış vektörden yukarı projeksiyonla (up-projection) türetilir:

$$k_t^C = W^{UK} c_t^{KV}, \quad W^{UK} \in \mathbb{R}^{(n_h \cdot d_h) \times d_c}$$
$$v_t^C = W^{UV} c_t^{KV}, \quad W^{UV} \in \mathbb{R}^{(n_h \cdot d_h) \times d_c}$$

### 3.2 Ayrık RoPE Paradigması
Eğer standart RoPE doğrudan $k_t^C$ tensörüne uygulansaydı, rotasyon matrisi pozisyona bağlı ($R_{\Theta, t}$) olduğundan yukarı projeksiyon matrisi $W^{UK}$ ile matris çarpımında yer değiştiremezdi (non-commutative). Bu durum önbelleğe $c_t^{KV}$ yerine tüm başların anahtarlarının kaydedilmesini zorunlu kılarak sıkıştırmayı imkansızlaştırırdı.

DeepSeek bu açmazı **Ayrık RoPE (Decoupled RoPE)** ile çözmüştür:
İçerik bilgisi ile pozisyon bilgisi iki bağımsız hatta ayrılır:
- **Pozisyon Sorgusu:** $q_{i,t}^R = \text{RoPE}(W^{QR} x_t), \quad W^{QR} \in \mathbb{R}^{(n_h \cdot d_R) \times d_{model}}$
- **Pozisyon Anahtarı:** $k_t^R = \text{RoPE}(W^{KR} x_t), \quad W^{KR} \in \mathbb{R}^{d_R \times d_{model}}$

Burada dikkat çeken devrim: $k_t^R$ **tüm başlar arasında paylaşılan TEK bir vektördür!**

### 3.3 İkili Dikkat Skoru Birleşimi
Sorgu başı $i$ ile anahtar adımı $j$ arasındaki nihai benzerlik skoru:

$$\text{Score}_{i,j} = \frac{(q_{i,t}^C \cdot k_{j}^C) + (q_{i,t}^R \cdot k_{j}^R)}{\sqrt{d_h + d_R}}$$

$$\text{Attention}_{i,j} = \text{Softmax}\left(\text{Score}_{i,j} + \text{Mask}_{i,j}\right)$$

---

## 4. Bellek Tasarruf Analizi ve Karşılaştırma

Çıkarım sırasında GPU VRAM'inde her token için saklanması gereken eleman sayıları:

| Dikkat Mimarisi | Katman Başına Token Boyutu (Eleman) | 16 Baş ($d_h=64$) Örneği | 32K Bağlam Bellek Tasarrufu |
| :--- | :---: | :---: | :---: |
| **Standart MHA** | $2 \cdot n_h \cdot d_h$ | 2,048 eleman | Referans (%0) |
| **GQA (8 grup)** | $2 \cdot (n_h / 8) \cdot d_h$ | 256 eleman | %87.5 tasarruf |
| **DeepSeek MLA** | $\mathbf{d_c + d_R}$ | **160 eleman** ($d_c=128, d_R=32$) | **%92.2 tasarruf!** |

DeepSeek MLA, GQA'ya kıyasla neredeyse iki kat daha az önbellek tüketirken, MHA'nın tüm başlarının bağımsız ifade yeteneğini eksiksiz korur!

---

## 5. Depomuzdaki Referans MLA Kütüphanesi

Depomuzdaki `src/mla.py` modülü:
- `MLALayerKVCache`: Sadece sıkıştırılmış $c_t^{KV}$ ve $k_t^R$ vektörlerini saklayan bellek-farkındalıklı önbellek.
- `MultiHeadLatentAttention`: İkili dikkat skoru, dinamik yukarı projeksiyon ve ayrık RoPE katmanı.
- `calculate_kv_cache_savings`: Bellek analitiği aracı.

Test etmek ve doğrulamak için:
```bash
python example_frontier_innovations.py
pytest tests/test_mla.py -v
```
