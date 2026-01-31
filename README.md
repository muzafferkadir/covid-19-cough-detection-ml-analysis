# COVID-19 Öksürük Siniflandirma Projesi 

Öksürük ve nefes seslerinden COVID-19 tespiti yapan derin ögrenme projesi.

**Veri Seti:** [Coswara](https://github.com/iiscleap/Coswara-Data) - PCR test sonuçlariyla dogrulanmis etiketler  
**En Iyi Sonuç:** AUC 0.86, F1 0.70, Accuracy 82%

##  Hizli Baslangiç (Sifirdan)

### 1. Projeyi klonla

```powershell
git clone <repo-url>
cd anomali
```

### 2. Ortami kur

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
python setup.py
```

Bu komut:
- Coswara veri setini indirir (~5GB)
- Ses dosyalarini çikarir
- Özellikleri extract eder

### 4. Egitim

```powershell
# Tek ses tipi ile hizli test
python train.py --sounds cough-heavy --epochs 50

# Tüm ses tipleri (en iyi sonuç - AUC 0.86)
python train.py --sounds cough-heavy cough-shallow breathing-deep breathing-shallow vowel-a vowel-e vowel-o counting-normal counting-fast
```

##  Modeller

| Model | AUC | F1 | Parametreler |
|-------|-----|----|--------------| 
| **MLP**  | 0.86 | 0.70 | 293K |
| Wider MLP | 0.85 | 0.68 | 933K |
| CNN1D | 0.85 | 0.68 | 306K |
| LSTM | 0.81 | 0.67 | 588K |
| Transformer | 0.79 | 0.65 | 277K |
| CRNN | 0.73 | 0.51 | 242K |

##  Ses Tipleri

| Tip | Açiklama |
|-----|----------|
| `cough-heavy` | Güçlü öksürük |
| `cough-shallow` | Hafif öksürük |
| `breathing-deep` | Derin nefes |
| `breathing-shallow` | Yüzeysel nefes |
| `vowel-a/e/o` | Sesli harf sesleri |
| `counting-normal/fast` | Sayi sayma |

##  Dosya Yapisi

```
anomali/
 setup.py               # Otomatik kurulum
 preprocess.py          # Özellik çikarma
 train.py               # Model egitimi
 requirements.txt       # Bagimliliklar
 Coswara-Data/          # Veri seti (otomatik indirilir)
    combined_data.csv
    Extracted_data/
 cached_features/       # Önbellek
     coswara/
```

##  Sonuçlar

Tüm 9 ses tipi kullanildiginda (234 özellik):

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
- **Egitim süresi:** ~15 saniye (RTX 4070 SUPER)
- **En iyi yaklasim:** Basit MLP + tüm ses tipleri

---

**Donanim:** NVIDIA GeForce RTX 4070 SUPER  
**Python:** 3.12
