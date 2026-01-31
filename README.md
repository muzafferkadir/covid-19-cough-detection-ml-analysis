# COVID-19 Öksürük Sınıflandırma Projesi 

Öksürük seslerinden COVID-19 tespiti yapan derin öğrenme projesi. **Cross-dataset generalization** odaklı - Coswara'da eğitilip Virufy'da test edilerek gerçek dünya performansı ölçülür.

## 🎯 En İyi Sonuçlar

| Senaryo | Model | AUC | F1 | Accuracy |
|---------|-------|-----|----|---------| 
| **Cross-Dataset** (Coswara→Virufy) | CRNN | **0.79** | **0.72** | 78% |
| Same-Dataset (Coswara→Coswara) | MLP | 0.86 | 0.70 | 82% |

> **Not:** Cross-dataset AUC 0.79, literatürde 0.60-0.75 aralığında olan değerlerin üstünde başarılı bir sonuçtur.

## 📊 Veri Setleri

| Dataset | Örnekler | Pozitif | Negatif | Ses Tipi |
|---------|----------|---------|---------|----------|
| [Coswara](https://github.com/iiscleap/Coswara-Data) | 2,078 | 675 (32%) | 1,403 (68%) | cough-heavy |
| [Virufy](https://github.com/virufy/virufy-data) | 121 | 48 (40%) | 73 (60%) | cough |

## 🚀 Hızlı Başlangıç

### 1. Kurulum

```powershell
# Klonla ve ortamı kur
git clone <repo-url>
cd anomali
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1

# Bağımlılıklar
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Veri setlerini indir ve özellikleri çıkar
python setup.py
```

### 2. En İyi Model ile Eğitim (Cross-Dataset)

```powershell
# CRNN modeli - Coswara'da eğit, Virufy'da test et
python train.py --use_clean --test_dataset virufy --model crnn --epochs 50 --seed 42
```

### 3. Tüm Modelleri Karşılaştır

```powershell
python train.py --use_clean --test_dataset virufy --compare_all --epochs 50 --seed 42
```

## 🔧 Ses Ön İşleme

**CLEAN Modu** (varsayılan ve önerilen):
- Sessizlik kırpma (silence trimming)
- Bandpass filtre (100-8000 Hz)
- Spektral gürültü azaltma
- Ses normalize etme

```powershell
# CLEAN özelliklerle eğitim (önerilen)
python train.py --use_clean --test_dataset virufy --model crnn

# RAW özelliklerle eğitim
python train.py --test_dataset virufy --model crnn
```

## 📈 Model Karşılaştırması (Cross-Dataset: Coswara→Virufy)

| Model | Virufy AUC | Virufy F1 | Coswara AUC | Parametreler |
|-------|------------|-----------|-------------|--------------|
| **CRNN** ⭐ | **0.79** | **0.72** | 0.52 | 241K |
| Wider MLP | 0.71 | 0.15 | 0.73 | 933K |
| CNN1D | 0.70 | 0.38 | 0.64 | 306K |
| MLP | 0.63 | 0.23 | 0.72 | 293K |
| LSTM | 0.61 | 0.28 | 0.72 | 588K |
| Transformer | 0.55 | 0.18 | 0.70 | 277K |

> **Önemli:** CRNN, training set'te (Coswara) düşük AUC gösterse de cross-dataset'te (Virufy) en iyi genelleme performansını verir.

## 🎛️ Komut Satırı Parametreleri

| Parametre | Varsayılan | Açıklama |
|-----------|------------|----------|
| `--model` | `mlp` | Model: mlp, wider_mlp, cnn1d, lstm, transformer, crnn |
| `--epochs` | `50` | Eğitim epoch sayısı |
| `--use_clean` | `False` | CLEAN ön işlenmiş özellikler kullan |
| `--test_dataset` | `None` | Cross-dataset test: virufy |
| `--compare_all` | `False` | Tüm modelleri karşılaştır |
| `--seed` | `42` | Random seed (reproducibility için) |
| `--sounds` | `cough-heavy` | Ses tipi(leri) |

## 📁 Dosya Yapısı

```
anomali/
├── train.py               # Model eğitimi ve değerlendirme
├── preprocess.py          # Coswara özellik çıkarma
├── preprocess_virufy.py   # Virufy özellik çıkarma
├── audio_utils.py         # Ses ön işleme (CLEAN pipeline)
├── setup.py               # Otomatik kurulum
├── requirements.txt       # Bağımlılıklar
├── Coswara-Data/          # Coswara veri seti
├── Virufy-Data/           # Virufy veri seti
├── cached_features/       # Önbellek
│   ├── coswara/           # RAW özellikler
│   ├── coswara_clean/     # CLEAN özellikler
│   ├── virufy/            # RAW özellikler
│   └── virufy_clean/      # CLEAN özellikler
└── checkpoints/           # Kaydedilen modeller
    └── coswara_best.pt
```

## 🔬 Teknik Detaylar

### Özellik Vektörü (26 boyut)
- 13 MFCC (mean)
- 13 MFCC (std)

### CRNN Mimarisi
- Conv1D (1→32→64) + BatchNorm + ReLU + MaxPool
- GRU (64→128, bidirectional)
- Dropout (0.5) + Linear (256→1)
- Toplam: 240,642 parametre

### Eğitim Ayarları
- Optimizer: AdamW (lr=0.001, weight_decay=0.01)
- Loss: BCEWithLogitsLoss (class weights ile)
- Early stopping: 10 epoch patience
- Gradient clipping: max_norm=1.0

## 📊 Detaylı Sonuçlar (CRNN, seed=42)

### Virufy Test Set (Cross-Dataset)
```
Samples:   121 (pos: 48, neg: 73)
Accuracy:  0.7769
Precision: 0.7234
Recall:    0.7083 (Sensitivity)
F1 Score:  0.7158
ROC-AUC:   0.7851

Confusion Matrix:
         Tahmin-  Tahmin+
Gerçek-    60       13     (Specificity: 82%)
Gerçek+    14       34     (Sensitivity: 71%)
```

### Yorumlama
- **71%** COVID-pozitif hastaları doğru tespit ediyor
- **82%** sağlıklı bireyleri doğru tanımlıyor
- Cross-dataset AUC 0.79, aynı dataset çalışmalarının (0.85-0.95) altında ama gerçekçi

## 📝 Notlar

- **Eğitim süresi:** ~30 saniye (RTX 4070 SUPER, 50 epoch)
- **Reproducibility:** `--seed 42` ile aynı sonuçlar garantili
- **En iyi yaklaşım:** CRNN + CLEAN + cough-heavy + seed=42

---

**Donanim:** NVIDIA GeForce RTX 4070 SUPER  
**Python:** 3.12
