# Bölüm 13: Seyrek Uzmanlar Karışımı (Sparse Mixture of Experts - MoE)

> *"In deep learning, model capacity is traditionally scaled by making layers wider or deeper, which proportionally increases the computation cost for every single token. Sparsely-gated Mixture of Experts breaks this tradeoff: it scales model capacity to hundreds of billions or trillions of parameters while keeping the FLOPs per token constant."*  
>  
> *"Derin öğrenmede model kapasitesi geleneksel olarak katmanları genişleterek veya derinleştirerek artırılır; bu da her bir token için hesaplama maliyetini doğrudan artırır. Seyrek kapılı Uzmanlar Karışımı (MoE) bu açmazı kırar: token başına düşen işlem yükünü (FLOPs) sabit tutarken model kapasitesini yüz milyarlarca veya trilyonlarca parametreye ölçekler."*  
> — **Noam Shazeer vd. (Google Brain, 2017 - *Outrageously Large Neural Networks*)**

---

## 1. Giriş ve Felsefi Arka Plan: Yoğun (Dense) vs Seyrek (Sparse) Modeller

Geleneksel Transformer modellerinde (GPT-3, LLaMA-1/2) her bir token, ağın tüm katmanlarındaki tüm ağırlık matrisleriyle işleme girer (**Dense Model**). Modelin bilgi dağarcığını ve parametre sayısını 10 katına çıkarmak, her çıkarım adımındaki hesaplama maliyetini de 10 katına çıkarır.

Buna karşılık **Seyrek Uzmanlar Karışımı (Sparse MoE)**, biyolojik beyindeki nöronal modülerliği taklit eder:
- Model bünyesinde $N$ adet uzman ileri besleme ağı (Feed-Forward Expert) barındırır.
- Her bir token için bir yönlendirici ağ (**Gating Network / Router**), o token için en yetkin $K$ adet uzmanı dinamik olarak seçer ($K \ll N$, örneğin 8 uzmandan en iyi 2'si).
- Diğer $N - K$ adet uzman o token için tamamen uyku modunda kalır (sıfır FLOP tüketimi).

```text
GELENEKSEL DENSE TRANSFORMER FFN:
x ───────────> [ Devasa FFN (Tüm Parametreler Aktif) ] ───────────> Çıktı

SPARSE MIXTURE OF EXPERTS (MoE):
             ┌──> [ Uzman 1 (Aktif - %65 ağırlık) ] ──┐
x ──> [Router]──> [ Uzman 2 (Uyuyor) ]                 ──> [Ağırlıklı Toplam] ──> Çıktı
             └──> [ Uzman 3 (Aktif - %35 ağırlık) ] ──┘
             └──> [ Uzman 4..8 (Uyuyor) ]
```

---

## 2. Top-K Gating Mekanizması ve Matematiksel Formülasyon

Yönlendirici ağ, $d_{model}$ boyutundaki girdi vektörünü $N$ adet uzmana eşleyen doğrusal bir projeksiyon katmanıdır:

$$H(x) = x \cdot W_g + \epsilon$$

Burada:
- $W_g \in \mathbb{R}^{d_{model} \times N}$: Öğrenilebilir yönlendirici matrisi.
- $\epsilon$: Eğitim sırasında uzmanlar arası keşfi (exploration) teşvik eden gürültü terimidir:
  $$\epsilon \sim \mathcal{N}(0, \text{Softplus}(x \cdot W_{noise}) + \epsilon_0)$$

### 2.1 Top-K Seçimi ve Olasılık Normalizasyonu
Tüm uzman logitleri arasından en yüksek skora sahip $K$ uzman seçilir:

$$\mathcal{T} = \text{TopK}(H(x), K)$$

Seçilen $K$ uzman haricindeki tüm uzmanların yönlendirme ağırlıkları $-\infty$ yapılarak yalnızca seçilen uzmanlar üzerinden Softmax hesaplanır:

$$P(x)_i = \begin{cases} \frac{\exp(H(x)_i)}{\sum_{j \in \mathcal{T}} \exp(H(x)_j)}, & i \in \mathcal{T} \\ 0, & i \notin \mathcal{T} \end{cases}$$

Nihai MoE FFN çıktısı, seçilen uzman çıktılarının ağırlıklı toplamıdır:

$$y = \sum_{i \in \mathcal{T}} P(x)_i \cdot \text{Expert}_i(x)$$

---

## 3. Uzman Çöküşü (Expert Collapse) ve Yardımcı Yük Dengeleme Kaybı

MoE mimarilerindeki en kritik patoloji **Uzman Çöküşü (Expert Collapse / Routing Collapse)** problemidir:
- Rastgele ilklendirme nedeniyle başlangıçta bir veya iki uzman diğerlerinden biraz daha iyi skor üretir.
- Router, tokenların çoğunu bu popüler uzmanlara göndermeye başlar.
- Bu uzmanlar daha fazla gradyan alarak daha da optimize olur; geri kalan uzmanlar ise hiç gradyan almayarak atıl kalır (**Winner-takes-all / Zengin daha da zenginleşir efekti**).

Bu felaketi önlemek için Switch Transformer ve ST-MoE tarafından geliştirilen **Yardımcı Yük Dengeleme Kaybı (Auxiliary Load Balancing Loss)** toplam eğitim kaybına eklenir:

$$\mathcal{L}_{aux} = \alpha \cdot N \sum_{i=1}^N f_i \cdot P_i$$

Burada:
1. $f_i$: Bir gruptaki tokenların uzman $i$'ye atanma sıklığı (dispatch fraction):
   $$f_i = \frac{1}{T} \sum_{t=1}^T \mathbb{I}(i \in \mathcal{T}_t)$$
2. $P_i$: Router'ın uzman $i$'ye atadığı ortalama yönlendirme olasılığı:
   $$P_i = \frac{1}{T} \sum_{t=1}^T \text{Softmax}(H(x_t))_i$$
3. $N$: Toplam uzman sayısı.
4. $\alpha$: Kayıp katsayısı (genellikle $0.01$).

### Matematiksel İspat: Neden $f_i \cdot P_i$?
Cauchy-Schwarz eşitsizliğine göre, $\sum f_i = 1$ ve $\sum P_i = 1$ kısıtları altında $\sum_{i=1}^N f_i P_i$ çarpım toplamı, ancak ve ancak tüm uzmanlar eşit yük aldığında ($f_i = P_i = \frac{1}{N}$) **minimum** değere ulaşır:

$$\min \sum_{i=1}^N f_i P_i = \sum_{i=1}^N \frac{1}{N} \cdot \frac{1}{N} = \frac{1}{N} \implies N \sum_{i=1}^N f_i P_i = 1.0$$

Eğer tek bir uzman tüm tokenları alırsa ($f_1 = 1, P_1 = 1$):
$$N \sum f_i P_i = N \cdot (1 \cdot 1) = N$$

Kayıp $N$ kat büyür! Dolayısıyla gradyan inişi, router'ı tüm uzmanlar arasında mükemmel bir iş yükü dengesi kurmaya zorlar.

---

## 4. Router Z-Loss (Sayısal Kararlılık Kalkanı)

ST-MoE (Zoph et al., 2022) ve PaLM çalışmalarında keşfedilen bir diğer problem, yönlendirici logitlerinin ($H(x)$) eğitim ilerledikçe kontrolsüzce büyümesidir. Bu durum FP16/BF16 eğitiminde taşma (overflow) ve gradyan patlamalarına yol açar.

**Router Z-Loss**, yönlendirici logitlerinin büyüklüğünü cezalandırır:

$$\mathcal{L}_z = \beta \cdot \frac{1}{T} \sum_{t=1}^T \log^2\left(\sum_{i=1}^N \exp(H(x)_{t,i})\right)$$

Bu kayıp, log-sum-exp değerini sıfıra yakın tutarak yönlendiricinin aşırı kesin (over-confident) kararlar almasını ve sayısal kararsızlık yaşamasını engeller.

---

## 5. Modern MoE Öncüleri Karşılaştırma Tablosu

| Model | Toplam Parametre | Aktif Parametre / Token | Uzman Sayısı ($N$) | Aktif Uzman ($K$) | Mimari Özellik |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Switch Transformer** | 1.6 Trilyon | ~100 Milyar | 128 - 2048 | Top-1 | Saf Kapasite Ölçeklemesi |
| **Mixtral 8x7B** | 46.7 Milyar | 12.9 Milyar | 8 | Top-2 | SwiGLU + RoPE MoE |
| **DeepSeek-V2** | 236 Milyar | 21 Milyar | 160 | Top-6 (+2 Paylaşımlı) | MLA + Fine-Grained MoE |
| **DeepSeek-V3** | 671 Milyar | 37 Milyar | 256 | Top-8 (+1 Paylaşımlı) | Multi-Token Prediction |
| **Qwen-1.5 MoE** | 14.3 Milyar | 2.7 Milyar | 64 | Top-4 | Paylaşımlı + Ayrık Uzmanlar |

---

## 6. Depomuzdaki Referans MoE Uygulaması

Projemizde `src/moe.py` altında eksiksiz bir MoE ekosistemi sunulmaktadır:
1. `TopKGating`: Top-K seçim, gürültülü yönlendirme, Aux Load Balancing Loss ve Router Z-Loss.
2. `SparseMoEFFN`: SwiGLU tabanlı bağımsız uzmanlar ve dinamik token yönlendirme.
3. `MoEDecoderBlock`: RoPE + RMSNorm + MoE entegrasyonu.
4. `DecoderOnlyMoE`: Uçtan uca eğitilebilir Causal Language Model.

Çalıştırmak ve test etmek için:
```bash
python example_frontier_innovations.py
pytest tests/test_moe.py -v
```
