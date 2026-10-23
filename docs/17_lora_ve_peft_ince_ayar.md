# Bölüm 17: Düşük Dereceli Uyarlama (Low-Rank Adaptation - LoRA & PEFT)

> *"An important property of neural networks is that weight matrices tend to have a low 'intrinsic dimension' when adapting to specific tasks. We propose Low-Rank Adaptation (LoRA), which freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture, greatly reducing the number of trainable parameters for downstream tasks without introducing inference latency."*  
>  
> *"Yapay sinir ağlarının önemli bir özelliği, belirli görevlere uyarlanırken ağırlık matrislerinin düşük bir 'içsel boyuta' (intrinsic dimension) sahip olma eğilimidir. Biz bu çalışmada, önceden eğitilmiş model ağırlıklarını donduran ve Transformer mimarisinin her katmanına eğitilebilir derece ayrıştırma matrisleri enjekte eden Low-Rank Adaptation (LoRA) yöntemini öneriyoruz. Bu yöntem, çıkarım gecikmesi yaratmaksızın alt görevler için eğitilebilir parametre sayısını devasa oranda azaltır."*  
> — **Edward Hu vd. (Microsoft Research, 2021 - *LoRA: Low-Rank Adaptation of Large Language Models*)**

---

## 1. Giriş: Tam İnce Ayar (Full Fine-Tuning) Çıkmazı

Trilyonlarca token ile eğitilmiş 70B parametreli bir modeli (LLaMA-3 70B) geleneksel tam ince ayar (Full Fine-Tuning) ile eğitmek:
- 140 GB model ağırlığı (16-bit)
- 140 GB gradyanlar
- 280 GB Adam optimizer durumları ($m$ ve $v$ momentleri)
- Toplamda **en az 560 GB VRAM** (8 adet A100 80GB GPU) gerektirir!

Ayrıca her bir yeni alt görev (kod üretimi, tıbbi teşhis, hukuki analiz) için modelin 140 GB'lık kopyasını diskte ve bellekte saklamak ekonomik olarak sürdürülemezdir.

---

## 2. LoRA'nın Matematiksel Temeli: Düşük Dereceli Matris Ayrışımı

LoRA, ağırlık güncelleme matrisinin ($\Delta W$) düşük dereceli olduğunu varsayar:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B \cdot A) x$$

Burada:
- $W_0 \in \mathbb{R}^{d_{out} \times d_{in}}$: Önceden eğitilmiş dondurulmuş taban ağırlık matrisi ($\text{requires\_grad} = \text{False}$).
- $A \in \mathbb{R}^{r \times d_{in}}$: $\mathcal{N}(0, \sigma^2)$ rassal Gauss dağılımı ile ilklendirilir.
- $B \in \mathbb{R}^{d_{out} \times r}$: Kesinlikle **0 (sıfır)** matrisi ile ilklendirilir.
- $r$: Düşük derece boyutu ($r \ll \min(d_{in}, d_{out})$, tipik olarak $4, 8, 16$).
- $\alpha$: Sabit bir ölçekleme katsayısı ($\frac{\alpha}{r}$ adaptör gradyanlarının büyüklüğünü dengeler).

```text
GELENEKSEL TAM İNCE AYAR:
x ──────────> [ W_0 + Delta_W (Tüm 4096 x 4096 Matris Eğitilir) ] ──────────> h

LORA (LOW-RANK ADAPTATION):
              ┌──> [ W_0 (Dondurulmuş, 4096 x 4096) ] ──────────────┐
x ────────────┤                                                     (+) ───> h
              └──> [ A (r x 4096) ] ──> [ B (4096 x r) ] * (alpha/r) ┘
```

### 2.1 Neden Başlangıçta $B = 0$?
Eğer $B = 0$ ise:
$$\Delta W_0 = \frac{\alpha}{r} (0 \cdot A) = \mathbf{0}$$
Eğitimin ilk adımında modelin çıktısı, dondurulmuş orijinal modelin çıktısıyla **birebir aynıdır**. Bu sayede önceden öğrenilmiş yetenekler (pre-trained knowledge) başlangıçta hiçbir sarsıntı yaşamaz ve adaptörler yumuşak bir biçimde öğrenmeye başlar.

---

## 3. Ağırlık Birleştirme (Weight Merging): Sıfır Çıkarım Ek Maliyeti

Diğer PEFT yöntemlerinin (prefix tuning, adapter prompt) aksine LoRA, çıkarım sırasında **hiçbir ek FLOPs veya gecikme (latency) yaratmaz**.

Eğitim tamamlandıktan sonra adaptör matrisleri doğrudan taban ağırlığına eklenir:

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} (B \cdot A)$$

Model sunulurken standart bir `nn.Linear` katmanı olarak çalışır; hiçbir ekstra tensör çarpımı veya dallanma gerekmez! Farklı bir göreve geçileceğinde ise $\frac{\alpha}{r} (B \cdot A)$ geri çıkarılarak (unmerge) başka bir adaptör takılabilir.

---

## 4. Parametre Tasarrufu Analizi

$d_{model} = 4096$ olan bir katmanda:
- Tam matris: $4096 \times 4096 = \mathbf{16{,}777{,}216}$ parametre.
- LoRA ($r = 8$): $(4096 \times 8) + (8 \times 4096) = 32{,}768 + 32{,}768 = \mathbf{65{,}536}$ parametre.
- **Parametre tasarrufu: %99.6!**

| Yöntem | Eğitilebilir Parametre | VRAM Gereksinimi | Çıkarım Gecikmesi |
| :--- | :---: | :---: | :---: |
| **Full Fine-Tuning** | %100 | ~560 GB (70B) | 0 ms |
| **Prompt Tuning** | < %0.1 | Düşük | Ekstra token maliyeti |
| **LoRA ($r=8$)** | **< %1.0** | **~80 GB (Tek GPU!)** | **0 ms (Merged)** |
| **QLoRA (4-bit LoRA)** | **< %1.0** | **~48 GB** | **Minimal dequantization** |

---

## 5. Depomuzdaki Referans LoRA Modülü (`src/lora.py`)

- `LoRALinear`: Taban doğrusal katmanı donduran ve $A, B$ adaptör matrislerini yöneten optimize katman.
- `apply_lora_to_model`: Modeldeki hedef modülleri (`w_q`, `w_v`, `w_k`, `w_o`) otomatik LoRA katmanına dönüştüren yardımcı fonksiyon.
- `merge_lora_weights` & `unmerge_lora_weights`: Çıkarım birleştirme ve geri alma yöneticisi.
- `count_trainable_parameters`: Eğitilebilir parametre analitiği.

Çalıştırma ve Test:
```bash
python example_alignment_and_peft.py
pytest tests/test_lora.py -v
```
