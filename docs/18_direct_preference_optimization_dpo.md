# Bölüm 18: Doğrudan Tercih Optimizasyonu (Direct Preference Optimization - DPO)

> *"Reinforcement Learning from Human Feedback (RLHF) is a complex and often unstable procedure, first fitting a reward model to a dataset of human preferences, and then fine-tuning a large language model with reinforcement learning (PPO) to maximize this reward without drifting too far from the original model. We present Direct Preference Optimization (DPO), which implicitly optimizes the same objective as RLHF with closed-form mathematical guarantees, completely bypassing the reward modeling and reinforcement learning phases."*  
>  
> *"İnsan Geri Bildirimiyle Pekiştirmeli Öğrenme (RLHF); önce insan tercihlerinden oluşan bir veri kümesine ödül modeli uyduran, ardından orijinal modelden fazla uzaklaşmadan bu ödülü maksimize etmek için büyük bir dil modelini PPO ile ince ayarlayan karmaşık ve ekseriyetle kararsız bir süreçtir. Biz bu çalışmada; ödül modelleme ve pekiştirmeli öğrenme aşamalarını tamamen devre dışı bırakan ve RLHF ile aynı hedefi kapalı form matematiksel garantilerle doğrudan optimize eden Direct Preference Optimization (DPO) yöntemini sunuyoruz."*  
> — **Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn (Stanford University, NeurIPS 2023 - *Direct Preference Optimization*)**

---

## 1. Giriş: Klasik RLHF ve PPO Çıkmazı

Geleneksel RLHF süreci üç aşamalı devasa bir boru hattıdır:
1. **SFT (Supervised Fine-Tuning):** Kaliteli talimat verisiyle modelin ön eğitilmesi.
2. **Ödül Modellemesi (Reward Modeling):** İnsanların iki yanıt arasından hangisini tercih ettiğini ($y_w \succ y_l$) tahmin eden bağımsız bir ödül modeli $r_\psi(x, y)$ eğitilmesi.
3. **PPO ile Pekiştirmeli Öğrenme:** Dört modelin aynı anda GPU belleğinde yaşamasını gerektiren (Politika Modeli, Referans Model, Değer/Eleştirmen Modeli, Ödül Modeli) ve aşırı hiperparametre duyarlılığı olan PPO döngüsü.

PPO eğitiminde gradyan patlamaları, ödül hackleme (*reward hacking*) ve katastrofik çöküşler son derece yaygındır.

---

## 2. DPO Matematiksel Çıkarsaması: Kapalı Form Ödül Eşitliği

Klasik RLHF hedef fonksiyonu şudur:

$$\max_{\pi_\theta} \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta} \left[ r(x, y) \right] - \beta \, \mathbb{D}_{\text{KL}}\left(\pi_\theta(y \mid x) \parallel \pi_{\text{ref}}(y \mid x)\right)$$

Bu kısıtlı optimizasyon probleminin analitik kapalı form çözümü şu formdadır:

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)$$

Burada $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)$ bölümleme fonksiyonudur.

### 2.1 Ödül Fonksiyonunun Yalnız Bırakılması
Yukarıdaki denklemde her iki tarafın doğal logaritmasını alarak ödülü ($r(x, y)$) politika olasılıkları cinsinden ifade edebiliriz:

$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

İşte DPO'nun çığır açan keşfi buradadır: **Ödül fonksiyonu, politika modelinin referans modele olan log-olasılık oranından başka bir şey değildir!**

### 2.2 Bradley-Terry Tercih Modeline Yerleştirme
Bradley-Terry modeline göre bir $y_w$ yanıtının $y_l$ yanıtına tercih edilme olasılığı:

$$p(y_w \succ y_l \mid x) = \sigma\left(r(x, y_w) - r(x, y_l)\right)$$

$r(x, y)$ ifadesini yerine yazdığımızda normalizasyon terimleri ($\beta \log Z(x)$) birbirini **tamamen götürür**:

$$r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}$$

---

## 3. DPO Kayıp Fonksiyonu (DPO Loss)

Negatif log-olabilirlik (NLL) üzerinden nihai kayıp fonksiyonu:

$$\mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

Burada:
- $\beta$: Referans modelden sapmayı kısıtlayan sıcaklık parametresi (genellikle 0.1).
- $\pi_\theta$: Güncellenen aktif dil modeli.
- $\pi_{\text{ref}}$: Dondurulmuş taban model.
- $\sigma$: Standart Sigmoid fonksiyonu.

---

## 4. Örtük Ödül ve Gradyan Dinamikleri

Kayıp fonksiyonunun gradyanı incelendiğinde sezgisel bir zarafet ortaya çıkar:

$$\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta \, \sigma\left(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\right) \left[ \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \right]$$

- Model yanlış tercihte bulunduğunda ($\hat{r}(y_l) > \hat{r}(y_w)$) gradyan katsayısı $\sigma(\cdot) \to 1.0$ olarak en güçlü itişi sağlar.
- Model doğru tercihe ulaştıkça katsayı $\sigma(\cdot) \to 0.0$ olarak gradyanı söndürür.
- Model tercih edilen $y_w$ yanıtının olasılığını artırırken, eşzamanlı olarak reddedilen $y_l$ yanıtının olasılığını bastırır.

---

## 5. Depomuzdaki Referans DPO Modülü (`src/dpo.py`)

- `compute_sequence_log_probs`: Token bazlı hedef logitlerinden toplam dizi olasılıklarını çıkaran vektörel fonksiyon.
- `dpo_loss`: Sigmoid log-oran kaybı, örtük ödül marjı ve tercih doğruluk metrikleri.
- `DPOTrainer`: Politika ve dondurulmuş referans modelleriyle uçtan uca çalışan tercih optimizasyonu motoru.

Çalıştırma ve Test:
```bash
python example_alignment_and_peft.py
pytest tests/test_dpo.py -v
```
