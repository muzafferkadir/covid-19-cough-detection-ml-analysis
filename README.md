# COVID-19 Öksürük Sınıflandırma Projesi 

Öksürük ve nefes seslerinden COVID-19 tespiti yapan derin öğrenme projesi.

**Veri Setleri:** 
- [Coswara](https://github.com/iiscleap/Coswara-Data) - PCR test sonuçlarıyla doğrulanmış etiketler (~2000 örnek)
- [Virufy](https://github.com/virufy/virufy-data) - Klinik ortamda toplanan öksürük sesleri (121 segmentli örnek)

**En İyi Sonuç:** AUC 0.86, F1 0.70, Accuracy 82% (Coswara)

## Hızlı Başlangıç (Sıfırdan)

### 1. Projeyi klonla

```powershell
git clone <repo-url>
cd anomali
```

### 2. Ortamı kur

```powershell
# Virtual environment
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1

# Kütüphaneler
pip install -r requirements.txt

# PyTorch (CUDA için)
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 3. Otomatik Kurulum

```powershell
# Her iki veri setini kur
python setup.py

# Sadece Coswara
python setup.py --dataset coswara

# Sadece Virufy
python setup.py --dataset virufy
```

Bu komut:
- Coswara veri setini indirir (~5GB)
- Virufy veri setini indirir (~50MB)
- Ses dosyalarını çıkarır
- Özellikleri extract eder

### 4. Eğitim

```powershell
# Tek ses tipi ile hızlı test
python train.py --sounds cough-heavy --epochs 50

# Tüm ses tipleri (en iyi sonuç - AUC 0.86)
python train.py --sounds cough-heavy cough-shallow breathing-deep breathing-shallow vowel-a vowel-e vowel-o counting-normal counting-fast
```

### 5. Cross-Dataset Evaluation (Coswara'da Eğit, Virufy'da Test)

```powershell
# Coswara'da eğit, Virufy'da test et
python train.py --sounds cough-heavy --test_dataset virufy

# Tüm modelleri karşılaştır (cross-dataset)
python train.py --compare_all --sounds cough-heavy --test_dataset virufy
```

## Modeller

| Model | AUC | F1 | Parametreler |
|-------|-----|----|--------------| 
| **MLP**  | 0.86 | 0.70 | 293K |
| Wider MLP | 0.85 | 0.68 | 933K |
| CNN1D | 0.85 | 0.68 | 306K |
| LSTM | 0.81 | 0.67 | 588K |
| Transformer | 0.79 | 0.65 | 277K |
| CRNN | 0.73 | 0.51 | 242K |

## Ses Tipleri (Coswara)

| Tip | Açıklama |
|-----|----------|
| `cough-heavy` | Güçlü öksürük |
| `cough-shallow` | Hafif öksürük |
| `breathing-deep` | Derin nefes |
| `breathing-shallow` | Yüzeysel nefes |
| `vowel-a/e/o` | Sesli harf sesleri |
| `counting-normal/fast` | Sayı sayma |

## Veri Setleri

### Coswara
- ~2000 kullanıcı
- 9 farklı ses tipi
- PCR doğrulamalı etiketler

### Virufy
- 16 hasta, 121 segmentli öksürük
- Klinik ortamda toplanmış
- PCR doğrulamalı etiketler

## Dosya Yapısı

```
anomali/
├── setup.py               # Otomatik kurulum
├── preprocess.py          # Coswara özellik çıkarma
├── preprocess_virufy.py   # Virufy özellik çıkarma
├── train.py               # Model eğitimi
├── requirements.txt       # Bağımlılıklar
├── Coswara-Data/          # Coswara veri seti
│   └── combined_data.csv
│   └── Extracted_data/
├── Virufy-Data/           # Virufy veri seti
│   └── clinical/
│       └── labels.csv
│       └── segmented/
└── cached_features/       # Önbellek
    ├── coswara/
    └── virufy/
```

## Sonuçlar

Tüm 9 ses tipi kullanıldığında (234 özellik):

```
Test Results:
  Accuracy:  0.8176
  Precision: 0.7471
  Recall:    0.6566
  F1 Score:  0.6989
  ROC-AUC:   0.8629

Confusion Matrix:
  TN:  186 | FP:   22
  FN:   34 | TP:   65
```

##  Notlar

- **Veri seti:** ~2000 hasta (680 pozitif, 1400 negatif)
- **Egitim s�resi:** ~15 saniye (RTX 4070 SUPER)
- **En iyi yaklasim:** Basit MLP + t�m ses tipleri

---

**Donanim:** NVIDIA GeForce RTX 4070 SUPER  
**Python:** 3.12
