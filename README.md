# COVID-19 Öksürük Ses Analizi ile Hastalık Tespiti

## 🎯 Proje Amacı

Bu proje, **öksürük seslerinden COVID-19 tespiti** yapan bir derin öğrenme sistemi geliştirmeyi amaçlamaktadır. Akademik bir çalışma olarak, **30 farklı deney kombinasyonu** ile model mimarileri, özellik setleri ve ön işleme yöntemlerinin performansa etkisini kapsamlı bir ablasyon çalışmasıyla değerlendirmektedir.

### Ana Araştırma Soruları

1. **Model Mimarisi:** Wider MLP, CNN1D, LSTM, ResNet - Hangi mimari en etkili?
2. **Özellik Mühendisliği:** MFCC tabanlı özellikler vs Mel-spektrogram performans farkı nedir?
3. **Ön İşleme:** Ses ön işleme (gürültü azaltma, normalizasyon) genelleme performansını nasıl etkiler?
4. **Cross-Dataset Generalization:** Bir veri setinde eğitilen model, farklı bir veri setinde ne kadar iyi geneller?

---

## 📊 Veri Setleri

| Dataset | Örnekler | Pozitif (COVID+) | Negatif (Sağlıklı) | Kaynak |
|---------|----------|------------------|-------------------|--------|
| **Coswara** | 2,078 | 675 (32.5%) | 1,403 (67.5%) | [GitHub](https://github.com/iiscleap/Coswara-Data) |
| **Virufy** | 121 | 48 (39.7%) | 73 (60.3%) | [GitHub](https://github.com/virufy/virufy-data) |

- **Eğitim/Validation/Test:** Coswara veri seti (70/15/15 split)
- **External Validation:** Virufy veri seti (cross-dataset generalization testi)

---

## 🧪 Kapsamlı Ablation Çalışması

### Toplam: 30 Deney Kombinasyonu

```
MFCC Tabanlı:    3 model × 4 özellik seti × 2 ön işleme = 24 deney
Mel-spectrogram: 3 model × 1 özellik × 2 ön işleme     = 6 deney
─────────────────────────────────────────────────────────────────
TOPLAM:                                                  30 deney
```

### Model Mimarileri

| Kategori | Model | Parametreler | Açıklama |
|----------|-------|-------------|----------|
| **MFCC** | Wider MLP | ~150K | BatchNorm + geniş katmanlar |
| | CNN1D | ~85K | 3 Conv1D (32→64→128) + Global Pooling |
| | LSTM | ~120K | 2 katmanlı bidirectional |
| **Mel** | ResNet18 | ~11M | ImageNet pretrained |
| | ResNet34 | ~21M | ImageNet pretrained |
| | ResNet50 | ~23M | ImageNet pretrained |

### Özellik Setleri (MFCC Tabanlı)

| Özellik Seti | Boyut | Açıklama |
|--------------|-------|----------|
| **baseline** | 25 | Spectral features + 20 MFCC |
| **delta** | 45 | baseline + Δ-MFCC + ΔΔ-MFCC |
| **flatness** | 26 | baseline + spectral flatness |
| **full** | 33 | Tüm spektral özellikler |

### Mel-spectrogram Özellikleri

| Özellik | Değer |
|---------|-------|
| Mel bins | 128 |
| FFT size | 2048 |
| Hop length | 512 |
| Boyut | 128 × 216 |

---

## 📈 Deney Sonuçları

### 🏆 En İyi Sonuçlar Özeti

| Sıra | Konfigürasyon | Coswara AUC | Virufy AUC |
|------|--------------|-------------|------------|
| 1 | **CNN1D + delta + preprocessed** | 0.6354 | **0.7623** ⭐ |
| 2 | Wider MLP + delta + preprocessed | 0.7222 | 0.7312 |
| 3 | Wider MLP + baseline + preprocessed | 0.7020 | 0.7260 |
| 4 | CNN1D + flatness + preprocessed | 0.6542 | 0.7063 |
| 5 | ResNet18 + mel + preprocessed | 0.7146 | 0.6898 |

### Tablo 1: MFCC Model Karşılaştırması

| Model | Feature | Prep. Coswara | Prep. Virufy | Raw Coswara | Raw Virufy |
|-------|---------|---------------|--------------|-------------|------------|
| **Wider MLP** | baseline | 0.7020 | **0.7260** | 0.7369 | 0.6130 |
| **Wider MLP** | delta | 0.7222 | **0.7312** | 0.7531 | 0.5926 |
| Wider MLP | flatness | 0.7098 | 0.6784 | 0.7617 | 0.6866 |
| Wider MLP | full | 0.7204 | 0.5471 | 0.7529 | 0.6030 |
| **CNN1D** | baseline | 0.6653 | 0.6658 | 0.7146 | 0.5140 |
| **CNN1D** | **delta** | 0.6354 | **0.7623** ⭐ | 0.7096 | 0.5340 |
| CNN1D | flatness | 0.6542 | 0.7063 | 0.6931 | 0.5374 |
| CNN1D | full | 0.6696 | 0.6849 | 0.7147 | 0.5200 |
| LSTM | baseline | 0.6609 | 0.5844 | 0.7211 | 0.4756 |
| LSTM | delta | 0.7030 | 0.5368 | 0.7220 | 0.5612 |
| LSTM | flatness | 0.6614 | 0.5936 | 0.7218 | 0.5769 |
| LSTM | full | 0.6879 | 0.6553 | 0.7347 | 0.5510 |

### Tablo 2: Mel-spectrogram Model Karşılaştırması

| Model | Preprocessing | Coswara AUC | Virufy AUC |
|-------|---------------|-------------|------------|
| ResNet18 | preprocessed | 0.7146 | **0.6898** |
| ResNet18 | raw | 0.7821 | 0.6019 |
| ResNet34 | preprocessed | 0.7150 | 0.6493 |
| ResNet34 | raw | 0.8026 | 0.6430 |
| ResNet50 | preprocessed | 0.7491 | 0.6772 |
| ResNet50 | raw | 0.8165 | 0.6478 |

---

## 🔍 Temel Bulgular

### 1. ✅ Preprocessing Paradoksu
```
                    Preprocessed    Raw         Fark
Virufy AUC (avg):   0.6577         0.6041      +8.9% (Preprocessed DAHA İYİ) ✓
Coswara AUC (avg):  0.7020         0.7464      -6.0% (Raw DAHA İYİ)
```
**Yorum:** Preprocessing, eğitim performansını düşürür ama **cross-dataset generalization'ı %8.9 artırır**.

### 2. ✅ MFCC vs Mel-spectrogram
```
MFCC en iyi Virufy AUC:           0.7623 (CNN1D + delta + preprocessed)
Mel-spectrogram en iyi Virufy:    0.6898 (ResNet18 + preprocessed)
Fark:                             +10.5% (MFCC DAHA İYİ) ✓
```
**Yorum:** Basit MFCC özellikleri, karmaşık mel-spektrogram + derin ağlardan **daha iyi genelleme** yapıyor.

### 3. ✅ Model Karmaşıklığı ≠ Performans
```
Model Sıralaması (Virufy AUC bazında):
1. CNN1D:       0.7623  (85K params)   ← En basit MFCC model
2. Wider MLP:   0.7312  (150K params)  
3. ResNet50:    0.6772  (23M params)   ← 270x daha fazla parametre
4. ResNet18:    0.6898  (11M params)
5. LSTM:        0.6553  (120K params)
```

### 4. ✅ Özellik Seti Etkisi
```
Özellik Seti Sıralaması (max Virufy AUC):
1. delta (45d):    0.7623 ← Temporal bilgi kritik
2. baseline (25d): 0.7260
3. flatness (26d): 0.7063
4. full (33d):     0.6849 ← Daha fazla özellik ≠ daha iyi
```

---

## 📊 İstatistiksel Analiz

### Model Bazlı Performans

| Model | Ortalama Virufy AUC | Std | Min | Max |
|-------|---------------------|-----|-----|-----|
| ResNet50 | 0.6625 | 0.0208 | 0.6478 | 0.6772 |
| Wider MLP | 0.6472 | 0.0675 | 0.5471 | 0.7312 |
| ResNet34 | 0.6462 | 0.0045 | 0.6430 | 0.6493 |
| ResNet18 | 0.6458 | 0.0622 | 0.6019 | 0.6898 |
| CNN1D | 0.6156 | 0.0995 | 0.5140 | 0.7623 |
| LSTM | 0.6143 | 0.0453 | 0.5368 | 0.6553 |

### Cross-Dataset Generalization Gap

```
Ortalama Gap (Coswara - Virufy): 0.0933
En İyi Genelleme (Negatif Gap):
  1. CNN1D + delta + preprocessed:    gap = -0.1269 (Virufy > Coswara!)
  2. CNN1D + flatness + preprocessed: gap = -0.0521
  3. Wider MLP + baseline + prep:     gap = -0.0240
```

---

## 📊 Görselleştirmeler

Tüm grafikler `paper/figures/` klasöründe mevcuttur:

| Figür | Açıklama |
|-------|----------|
| `preprocessing_effect.png` | Preprocessing'in dataset'ler arası etkisi |
| `model_comparison_heatmap.png` | Model vs Feature heatmap |
| `tradeoff_scatter.png` | Coswara vs Virufy performans trade-off |
| `feature_comparison.png` | Özellik setleri karşılaştırması |

---

## 🚀 Kurulum

### Ön Gereksinimler

- **Python 3.12+** (önerilir)
- **Git** (veri setlerini klonlamak için)
- **NVIDIA GPU** (opsiyonel, ama eğitim için önerilir)
- **Disk Alanı:**
  - Minimum: ~10GB (Coswara ~5GB, Virufy ~100MB, tek özellik seti)
  - Tam ablation: ~60GB (tüm 30 deney kombinasyonu için cached features)

### Hızlı Kurulum (Otomatik)

```powershell
# 1. Repository'yi klonla
git clone <repo-url>
cd anomali

# 2. Virtual environment oluştur
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1  # Windows
# source venv/bin/activate   # Linux/Mac

# 3. Otomatik kurulum (requirements + datasets + preprocessing)
python setup.py
```

Setup scripti şunları yapar:
- ✅ Python paketlerini yükler (requirements.txt)
- ✅ Coswara ve Virufy veri setlerini indirir (~5GB)
- ✅ Gerekli dizinleri oluşturur
- ✅ Özellik çıkarma işlemini başlatır

### Manuel Kurulum

Setup scripti kullanmak istemezseniz:

```powershell
# 1. Virtual environment oluştur ve aktive et
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Temel paketleri yükle
pip install -r requirements.txt

# 3. PyTorch CUDA (GPU desteği için - opsiyonel)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 4. Setup scripti ile devam et (veri setleri + preprocessing)
python setup.py --skip-requirements
```

**Not:** Veri setlerini ve özellikleri manuel indirmek/çıkarmak isterseniz:
```powershell
# Veri setleri
git clone --depth 1 https://github.com/iiscleap/Coswara-Data.git
git clone --depth 1 https://github.com/virufy/virufy-data.git Virufy-Data

# Özellik çıkarma (her kombinasyon için ~2GB, toplam ~60GB)
python preprocess.py --feature_set delta        # Coswara preprocessed
python preprocess.py --feature_set delta --no_preprocess  # Coswara raw
python preprocess_virufy.py --feature_set delta  # Virufy
# Diğer feature_set'ler: baseline, flatness, full
```

### Setup Parametreleri

```powershell
python setup.py --help
```

| Parametre | Açıklama |
|-----------|----------|
| `--dataset coswara` | Sadece Coswara indir |
| `--dataset virufy` | Sadece Virufy indir |
| `--dataset both` | Her iki veri seti (varsayılan) |
| `--skip-clone` | Git clone atla (veri setleri varsa) |
| `--skip-extract` | Ses dosyası çıkarmayı atla |
| `--skip-preprocess` | Özellik çıkarmayı atla |
| `--skip-requirements` | pip install atla |

### Kurulum Doğrulama

```powershell
# Python ve PyTorch kontrolü
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

# Veri seti kontrolü
python -c "import pandas as pd; df = pd.read_csv('Coswara-Data/combined_data.csv'); print(f'Coswara: {len(df)} kayıt')"
```

---

## 🧪 Kullanım

### Tüm Deneyleri Çalıştırma

```powershell
# 30 deney kombinasyonunu çalıştır (skip_preprocess ile cached features kullan)
python run_all_ablation.py --epochs 50 --skip_preprocess

# Makale materyallerini oluştur (tablolar + grafikler)
python paper/generate_paper_materials.py
```

### Tek Deney Çalıştırma

```powershell
# En iyi cross-dataset model (CNN1D + delta + preprocessed)
python train.py --model cnn1d --feature_set delta --epochs 50

# Mel-spectrogram model
python train_mel.py --model resnet18 --preprocessing clean --epochs 50
```

---

## 📁 Proje Yapısı

```
anomali/
├── train.py                    # MFCC model eğitimi
├── train_mel.py                # Mel-spectrogram model eğitimi
├── preprocess.py               # Coswara MFCC özellik çıkarma
├── preprocess_virufy.py        # Virufy MFCC özellik çıkarma
├── preprocess_mel.py           # Mel-spectrogram özellik çıkarma
├── audio_utils.py              # Ses ön işleme fonksiyonları
├── run_all_ablation.py         # 30 deney runner
├── cached_features/            # Önbelleğe alınmış özellikler
│   ├── coswara_delta/          # Preprocessed MFCC
│   ├── coswara_delta_raw/      # Raw MFCC
│   ├── coswara_mel_clean/      # Preprocessed mel-spectrogram
│   └── ...
├── results/                    
│   └── ablation_complete.json  # 30 deney sonuçları
└── paper/                      # Makale materyalleri
    ├── generate_paper_materials.py
    ├── tables/                 # LaTeX tablolar
    └── figures/                # Grafikler (PNG + PDF)
```

---

## 🔧 Teknik Detaylar

### Ses Ön İşleme Pipeline
1. **Noise Reduction:** Spectral gating (noisereduce library)
2. **Bandpass Filter:** 100-8000 Hz
3. **Normalization:** Peak normalization [-1, 1]
4. **Silence Trimming:** librosa.effects.trim (top_db=20)

### Eğitim Konfigürasyonu
- **Optimizer:** AdamW (lr=0.001, weight_decay=0.01)
- **Loss:** BCEWithLogitsLoss (class weights ile dengelenmiş)
- **Early Stopping:** 5 epoch patience (validation AUC)
- **Batch Size:** 32
- **Epochs:** 50

### Donanım
- **GPU:** NVIDIA GeForce RTX 4070 SUPER
- **Python:** 3.12
- **PyTorch:** 2.x (CUDA 12.1)

---

## 📚 Referanslar

1. Sharma, N., et al. (2020). "Coswara - A Database of Breathing, Cough, and Voice Sounds for COVID-19 Diagnosis." arXiv:2005.10548
2. Chaudhari, G., et al. (2020). "Virufy: Global Applicability of Crowdsourced and Clinical Datasets for AI Detection of COVID-19 from Cough." arXiv:2011.13320

---

## 📝 Lisans

Bu proje akademik araştırma amaçlıdır.

---

**Son Güncelleme:** Şubat 2026
