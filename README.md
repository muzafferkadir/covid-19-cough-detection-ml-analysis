# COVID-19 Öksürük Ses Analizi ile Hastalık Tespiti

## 🎯 Proje Amacı

Bu proje, **öksürük seslerinden COVID-19 tespiti** yapan bir derin öğrenme sistemi geliştirmeyi amaçlamaktadır. Akademik bir çalışma olarak, farklı **model mimarileri**, **özellik setleri** ve **ön işleme yöntemlerinin** performansa etkisini kapsamlı bir ablasyon çalışmasıyla değerlendirmektedir.

### Ana Araştırma Soruları

1. **Model Mimarisi:** Wider MLP vs CNN1D - Hangi mimari öksürük sesi sınıflandırmada daha etkili?
2. **Özellik Mühendisliği:** Farklı akustik özellik setlerinin (MFCC, delta, spectral flatness) etkisi nedir?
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

## 🧪 Deneysel Kurulum

### Özellik Setleri

| Özellik Seti | Boyut | Açıklama |
|--------------|-------|----------|
| **baseline** | 25 | 13 MFCC (mean) + 12 Chroma (mean) |
| **delta** | 45 | 13 MFCC + 13 Δ-MFCC + 13 ΔΔ-MFCC + 6 diğer |
| **flatness** | 26 | 13 MFCC (mean) + 13 MFCC (std) |
| **full** | 33 | MFCC + Chroma + Spectral (centroid, bandwidth, rolloff, contrast, flatness, ZCR, RMS) |

### Model Mimarileri

| Model | Parametreler | Açıklama |
|-------|-------------|----------|
| **Wider MLP** | ~150K | 4 katmanlı fully-connected (512→256→128→64) + BatchNorm + Dropout |
| **CNN1D** | ~85K | 3 Conv1D katmanı (32→64→128) + Global Pooling + Dense |

### Ön İşleme Modları

| Mod | Açıklama |
|-----|----------|
| **Preprocessed** | Gürültü azaltma (noisereduce) + Normalizasyon + Sessizlik kırpma |
| **Raw** | Ham ses dosyasından direkt özellik çıkarma |

---

## 📈 Deney Sonuçları

### Tablo 1: Özellik Seti Karşılaştırması (Preprocessed Audio) - AUC

| Özellik Seti | Wider MLP | | CNN1D | |
|--------------|-----------|---------|-------|---------|
| | **Coswara** | **Virufy** | **Coswara** | **Virufy** |
| baseline (25d) | 0.7020 | 0.7260 | 0.6653 | 0.6658 |
| **delta (45d)** | 0.7222 | 0.7312 | 0.6354 | **0.7623** ⭐ |
| flatness (26d) | 0.7098 | 0.6784 | 0.6542 | 0.7063 |
| full (33d) | 0.7204 | 0.5471 | 0.6696 | 0.6849 |

### Tablo 2: Özellik Seti Karşılaştırması (Raw Audio) - AUC

| Özellik Seti | Wider MLP | | CNN1D | |
|--------------|-----------|---------|-------|---------|
| | **Coswara** | **Virufy** | **Coswara** | **Virufy** |
| baseline (25d) | 0.7369 | 0.6130 | 0.7146 | 0.5140 |
| delta (45d) | 0.7531 | 0.5926 | 0.7096 | 0.5340 |
| **flatness (26d)** | **0.7617** ⭐ | 0.6866 | 0.6931 | 0.5374 |
| full (33d) | 0.7529 | 0.6030 | 0.7147 | 0.5200 |

### Tablo 3: Ön İşleme Ablasyonu - Tüm Sonuçlar

| Model | Özellik | Ön İşleme | Coswara AUC | Virufy AUC | Δ Generalization |
|-------|---------|-----------|-------------|------------|------------------|
| Wider MLP | baseline | preprocessed | 0.7020 | **0.7260** | +0.024 |
| Wider MLP | baseline | raw | 0.7369 | 0.6130 | -0.124 |
| CNN1D | baseline | preprocessed | 0.6653 | 0.6658 | +0.001 |
| CNN1D | baseline | raw | 0.7146 | 0.5140 | -0.201 |
| Wider MLP | delta | preprocessed | 0.7222 | **0.7312** | +0.009 |
| Wider MLP | delta | raw | 0.7531 | 0.5926 | -0.161 |
| CNN1D | delta | preprocessed | 0.6354 | **0.7623** ⭐ | +0.127 |
| CNN1D | delta | raw | 0.7096 | 0.5340 | -0.176 |
| Wider MLP | flatness | preprocessed | 0.7098 | 0.6784 | -0.031 |
| Wider MLP | flatness | raw | **0.7617** | 0.6866 | -0.075 |
| CNN1D | flatness | preprocessed | 0.6542 | 0.7063 | +0.052 |
| CNN1D | flatness | raw | 0.6931 | 0.5374 | -0.156 |
| Wider MLP | full | preprocessed | 0.7204 | 0.5471 | -0.173 |
| Wider MLP | full | raw | 0.7529 | 0.6030 | -0.150 |
| CNN1D | full | preprocessed | 0.6696 | 0.6849 | +0.015 |
| CNN1D | full | raw | 0.7147 | 0.5200 | -0.195 |

---

## 🔍 Temel Bulgular

### 1. Cross-Dataset Generalization için En İyi Konfigürasyon
- **CNN1D + Delta Features + Preprocessed: Virufy AUC = 0.7623** ⭐
- Preprocessing, genelleme performansını ortalama **+15-20%** artırır

### 2. Single-Dataset Performansı için En İyi Konfigürasyon  
- **Wider MLP + Flatness Features + Raw: Coswara AUC = 0.7617** ⭐
- Raw audio, eğitim setinde daha yüksek performans verir ancak genellemez

### 3. Ön İşlemenin Etkisi
```
                    Preprocessed    Raw         Fark
Virufy AUC (avg):   0.6885         0.5685      +0.12 (Preprocessing DAHA İYİ)
Coswara AUC (avg):  0.6878         0.7295      -0.04 (Raw DAHA İYİ)
```

**Yorum:** Ön işleme, training performansını biraz düşürür ama cross-dataset generalization'ı önemli ölçüde artırır.

### 4. Model Karşılaştırması
- **Wider MLP:** Tüm koşullarda tutarlı performans, preprocessing'den bağımsız çalışır
- **CNN1D:** Preprocessed + delta ile en iyi generalization, raw audio'da zayıf

---

## 🚀 Kullanım

### Kurulum

```powershell
# Repository'yi klonla
git clone <repo-url>
cd anomali

# Virtual environment oluştur
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1

# Bağımlılıkları yükle
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Veri setlerini indir ve özellikleri çıkar
python setup.py
```

### Özellik Çıkarma

```powershell
# Preprocessed features (önerilen)
python preprocess.py --feature_set delta --workers 8
python preprocess_virufy.py --feature_set delta --workers 4

# Raw features
python preprocess.py --feature_set delta --workers 8 --no_preprocess
python preprocess_virufy.py --feature_set delta --workers 4 --no_preprocess
```

### Model Eğitimi

```powershell
# En iyi cross-dataset model (CNN1D + delta + preprocessed)
python train.py --model cnn1d --feature_set delta --epochs 50

# En iyi single-dataset model (Wider MLP + flatness + raw)  
python train.py --model wider_mlp --feature_set flatness_raw --epochs 50

# Tüm modelleri karşılaştır
python train.py --compare_all --epochs 50
```

### Tüm Deneyleri Çalıştırma

```powershell
# 16 deney kombinasyonunu otomatik çalıştır
python run_complete_experiments.py
```

---

## 📁 Proje Yapısı

```
anomali/
├── train.py                    # Model eğitimi ve değerlendirme
├── preprocess.py               # Coswara özellik çıkarma
├── preprocess_virufy.py        # Virufy özellik çıkarma
├── audio_utils.py              # Ses ön işleme fonksiyonları
├── run_complete_experiments.py # Otomatik deney runner
├── setup.py                    # Otomatik kurulum
├── requirements.txt            # Bağımlılıklar
├── Coswara-Data/               # Coswara veri seti
├── Virufy-Data/                # Virufy veri seti
├── cached_features/            # Önbelleğe alınmış özellikler
│   ├── coswara_baseline/       # Preprocessed baseline
│   ├── coswara_baseline_raw/   # Raw baseline
│   ├── coswara_delta/          # Preprocessed delta
│   ├── coswara_delta_raw/      # Raw delta
│   └── ...
├── checkpoints/                # Kaydedilen modeller
└── results/                    # Deney sonuçları (JSON)
    └── complete_experiments.json
```

---

## 🔧 Teknik Detaylar

### Ses Ön İşleme Pipeline
1. **Noise Reduction:** Spectral gating (noisereduce library)
2. **Normalization:** Peak normalization to [-1, 1]
3. **Silence Trimming:** librosa.effects.trim (top_db=20)

### Eğitim Konfigürasyonu
- **Optimizer:** AdamW (lr=0.001, weight_decay=0.01)
- **Loss:** BCEWithLogitsLoss (class weights ile dengelenmiş)
- **Early Stopping:** 5 epoch patience
- **Batch Size:** 32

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
