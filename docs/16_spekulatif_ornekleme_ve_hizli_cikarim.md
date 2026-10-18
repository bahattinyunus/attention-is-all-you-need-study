# Bölüm 16: Spekülatif Kod Çözme ve Hızlı Çıkarım (Speculative Decoding)

> *"Inference of large language models is typically memory-bandwidth bound: each generated token requires reading the entire model parameters from GPU memory, while performing very little computation per parameter. Speculative Decoding breaks this paradigm: a small, fast draft model generates candidate tokens, which are then verified in parallel by the large target model in a single forward pass. Crucially, through specialized rejection sampling, the output distribution is mathematically guaranteed to match that of the target model exactly."*  
>  
> *"Büyük dil modellerinin çıkarımı tipik olarak bellek bant genişliği darboğazına bağlıdır: her bir üretilen token tüm model parametrelerinin GPU belleğinden okunmasını gerektirirken, parametre başına çok az hesaplama gerçekleştirilir. Spekülatif Kod Çözme bu paradigmayı kırar: küçük ve hızlı bir taslak model aday tokenlar üretir ve bu adaylar büyük hedef model tarafından tek bir ileri geçişte paralel olarak doğrulanır. En önemlisi, özel bir reddetmeli örnekleme mekanizması sayesinde üretilen çıktı dağılımının hedef modelin saf dağılımıyla matematiksel olarak birebir aynı kalması garanti edilir."*  
> — **Yaniv Leviathan, Matan Kalman, Yossi Matias (Google Research, 2023 - *Fast Inference from Transformers via Speculative Decoding*)**

---

## 1. Giriş: Otoregresif Üretimin Bellek Darboğazı

Standart otoregresif metin üretiminde her yeni token için model baştan sona çalıştırılmak zorundadır:

$$N \text{ token üretimi} \implies \mathbf{N \text{ adet ardışıl ileri geçiş (sequential forward pass)}}$$

70B parametreli bir modelde tek bir token üretmek için 140 GB ağırlık matrisinin GPU HBM belleğinden okunması gerekir. GPU işlem birimleri (ALU) verinin gelmesini beklerken %90'ın üzerinde atıl kalır (**Memory-Bound Execution**).

Buna karşın modern GPU'lar tek bir token işlemek ile 5 tokenı aynı anda işlemek arasında neredeyse aynı süreyi harcar! Spekülatif kod çözme bu donanım asimetrisinden yararlanır.

---

## 2. Çalışma Prensibi: Taslak (Draft) ve Hedef (Target) Modelleri

```text
1. ADIM: TASLAK MODEL (1B - Hızlı)
   "Güneş" ──> "doğudan" ──> "doğar" ──> "ve"   [gamma = 3 aday üretilir]

2. ADIM: HEDEF MODEL (70B - Akıllı)
   ["Güneş", "doğudan", "doğar", "ve"]  ──> TEK BİR İLERİ GEÇİŞ (O(1) süre)

3. ADIM: REDDETMELİ ÖRNEKLEME DOĞRULAMASI
   - "doğudan" : P_target / P_draft yüksek ──> KABUL (✓)
   - "doğar"   : P_target / P_draft yüksek ──> KABUL (✓)
   - "ve"      : P_target / P_draft düşük  ──> RED (✗) ──> Düzelt: "batıdan"

SONUÇ: Hedef model tek bir adımda 3 token üretti! (3 kat hızlanma)
```

---

## 3. Matematiksel İspat: Hedef Model Dağılımının Değişmezliği Garantisi

Spekülatif kod çözme bir yaklaşık (heuristic) yöntem değildir; **hedef modelin dağılımını kesin olarak koruyan kesin (exact) bir algoritmadır**.

### Teorem
Hedef modelin olasılık dağılımı $p(x)$, taslak modelin olasılık dağılımı $q(x)$ olsun.
1. Taslak modelden bir $x \sim q(x)$ adayı örneklenir.
2. Bir rassal sayı $r \sim \mathcal{U}(0, 1)$ çekilir.
3. Eğer $r < \min\left(1, \frac{p(x)}{q(x)}\right)$ ise $x$ **kabul edilir**.
4. Aksi takdirde $x$ **reddedilir** ve yeni bir token şu düzeltilmiş dağılımdan örneklenir:
   $$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_{y} \max(0, p(y) - q(y))}$$

### İspat
Nihai seçilen tokenın olasılığı, adayın kabul edilme olasılığı ile reddedilip yerine yenisinin seçilme olasılığının toplamıdır:

$$\mathbb{P}(\text{Token} = x) = \mathbb{P}(\text{Aday} = x \text{ ve Kabul}) + \mathbb{P}(\text{Reddedilme}) \cdot p'(x)$$

1. **Kabul edilme terimi:**
   $$\mathbb{P}(\text{Aday} = x \text{ ve Kabul}) = q(x) \cdot \min\left(1, \frac{p(x)}{q(x)}\right) = \min(q(x), p(x))$$

2. **Toplam kabul olasılığı:**
   $$\beta = \sum_{y} \min(q(y), p(y))$$

3. **Toplam ret olasılığı:**
   $$1 - \beta = 1 - \sum_{y} \min(q(y), p(y)) = \sum_{y} (p(y) - \min(q(y), p(y))) = \sum_{y} \max(0, p(y) - q(y))$$

4. **Yerine koyulduğunda:**
   $$\mathbb{P}(\text{Token} = x) = \min(q(x), p(x)) + (1 - \beta) \cdot \frac{\max(0, p(x) - q(x))}{1 - \beta}$$
   $$\mathbb{P}(\text{Token} = x) = \min(q(x), p(x)) + \max(0, p(x) - q(x)) = \mathbf{p(x)}$$

$\mathbb{P}(\text{Token} = x) = p(x)$ eşitliği kesin olarak sağlanır!
Model ne kadar spekülatif aday üretirse üretsin, nihai metin kalitesi ve dağılımı büyük hedef modelin saf çıktısıyla **birebir matematiksel olarak eşittir**!

---

## 4. Beklenen Hızlanma ve Kabul Oranı

Bir adımda kabul edilen beklenen token sayısı:

$$\mathbb{E}[\text{Token / Adım}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$$

Burada $\alpha$ ortalama kabul oranı (tipik olarak %70 - %85), $\gamma$ ise spekülasyon derinliğidir.
Pratikte bu yöntem; çıkarım doğruluğundan tek bir bit dahi ödün vermeden **2.0x ila 3.5x kat hızlanma** sağlar!

---

## 5. Depomuzdaki Referans Uygulama (`src/speculative_decoding.py`)

- `SpeculativeDecoder`: Taslak ve hedef modelleri paralel orkestre eden sınıf.
- `_get_probs` & `_sample_from_logits`: Sıcaklık ve Top-k/Top-p korumalı olasılık hesaplayıcı.
- Rejection Sampling motoru: Dağılım farkından $\max(0, P_{target} - P_{draft})$ otomatik düzeltme örneklemesi.
- Performans analitiği: Kabul oranı (%), çıkarım süresi ve saniye başına üretilen token sayısı.

Çalıştırma ve Test:
```bash
python example_frontier_innovations.py
pytest tests/test_speculative_decoding.py -v
```
