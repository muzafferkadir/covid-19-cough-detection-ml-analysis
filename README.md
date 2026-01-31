# COVID-19 Öksürük Sınıflandırma Projesi 🦠

Bu proje, öksürük seslerinden COVID-19 tespiti yapmak için derin öğrenme modelleri kullanır. **COUGHVID** veri seti üzerinde eğitilmiştir.

## � Veri Seti İndirme

Eğer `coughvid_20211012/` klasörü yoksa, COUGHVID veri setini buradan indirin:

**🔗 [COUGHVID Dataset - Zenodo](https://zenodo.org/records/7024894)**

İndirdikten sonra dosyaları `coughvid_20211012/` klasörüne çıkarın.

## �🚀 Hızlı Başlangıç

### 1. Kurulum

```powershell
# Virtual environment oluştur (Python 3.12 ile)
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1

# Temel kütüphaneleri kur
pip install -r requirements.txt

# CUDA destekli PyTorch kur
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Veri Hazırlama (Bir kez yapılır)

Ses dosyalarından özellikleri çıkarıp diske kaydeder (önbellekleme).

**Audio Enhancement varsayılan olarak açıktır:**

- ✅ Sessizlik kaldırma (Silence Removal)
- ✅ Gürültü azaltma (Noise Reduction)  
- ✅ Peak normalization

```powershell
# Tüm özellikleri çıkar (Audio Enhancement dahil)
python preprocess.py --feature mel --workers 8
# MFCC
python preprocess.py --feature mfcc --workers 8
# Scalogram (daha yavaş ama yine de paralel)
python preprocess.py --feature scalogram --workers 8
# Combined
python preprocess.py --feature combined --workers 8

# Tek satırda hepsini çalıştır:
python preprocess.py --feature mel; python preprocess.py --feature mfcc; python preprocess.py --feature scalogram; python preprocess.py --feature combined

# Enhancement OLMADAN çıkarmak için (karşılaştırma amaçlı):
python preprocess.py --feature mel --no-enhance
```

### 3. Modeli Eğitme

Önbelleklenmiş verilerle model eğitimi (RTX 4070 SUPER ile epoch başına ~15 sn).

```powershell
# CNN2D modelini Mel özellikleri ile eğit
python train_fast.py --model cnn2d --feature mel --epochs 30

# ResNet-50 (Transfer Learning) ile eğit
python train_fast.py --model resnet50 --feature mel --epochs 30

# CRNN (CNN + BiLSTM) modelini Scalogram ile eğit
python train_fast.py --model crnn --feature scalogram --epochs 30
```

## 🧠 Modeller

| Model | Açıklama | Parametreler | Kullanım Alanı |
|-------|----------|--------------|----------------|
| **CNN2D** | 2D konvolüsyonel ağ | ~1.7M | Genel amaçlı, hızlı |
| **ResNet-50** | Transfer Learning (ImageNet) | ~24M | En yüksek performans |
| **CRNN** | CNN + BiLSTM + Attention | ~2M | Zaman serisi analizi |
| **CNN1D** | 1D konvolüsyonel ağ | ~1.5M | Ham ses sinyali |

## 🎵 Özellik Türleri

| Özellik | Açıklama | Boyut |
|---------|----------|-------|
| **mel** | Mel-spektrogram | 128 x 259 |
| **mfcc** | MFCC + delta + delta2 | 120 x 259 |
| **scalogram** | Wavelet Transform (CWT) | 128 x 130 |
| **combined** | Mel + MFCC + ZCR | 249 x 259 |

## 📂 Dosya Yapısı

```
anomali/
├── preprocess.py          # Özellik çıkarma + Audio Enhancement
├── train_fast.py          # Hızlı eğitim (cached data)
├── models.py              # CNN1D, CNN2D, CRNN, ResNet-50
├── feature_extraction.py  # Mel, MFCC, Scalogram, Audio Enhancement
├── data_loader.py         # COUGHVID veri yükleyici
├── evaluate.py            # Metrik hesaplamaları
├── cached_features/       # Önbelleklenmiş özellikler
│   ├── mel/
│   ├── mfcc/
│   ├── scalogram/
│   └── combined/
└── results/               # Eğitim sonuçları
```

## 📊 Sonuçlar

Eğitim sonuçları ve grafikler `results/` klasörüne kaydedilir:

- `training_history.png`: Loss ve Accuracy grafikleri
- `confusion_matrix.png`: Hata matrisi
- `results.json`: Sayısal test sonuçları

---
**Donanım**: NVIDIA GeForce RTX 4070 SUPER (12.9 GB)
**Python**: 3.12
**Veri**: ~34,000 öksürük kaydı (COUGHVID)
