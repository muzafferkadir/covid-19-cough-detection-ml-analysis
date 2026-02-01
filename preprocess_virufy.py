"""
COVID-19 Detection - Feature Extraction from Virufy Dataset
Extracts audio features with preprocessing. Multiple feature sets available.

Virufy dataset: https://github.com/virufy/virufy-data
Contains clinical cough recordings labeled with COVID-19 PCR test results.

Dataset structure:
    Virufy-Data/
    └── clinical/
        ├── labels.csv
        ├── original/
        └── segmented/
            ├── pos/  (COVID positive coughs)
            └── neg/  (COVID negative coughs)

Usage:
    python preprocess_virufy.py                         # Default (baseline)
    python preprocess_virufy.py --feature_set baseline  # 25-dim
    python preprocess_virufy.py --feature_set delta     # 45-dim (+MFCC Delta)
    python preprocess_virufy.py --workers 4
"""

import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from tqdm import tqdm
from typing import Optional, Tuple
import argparse
import multiprocessing as mp
from functools import partial
import warnings

# Suppress librosa warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)

# Parameters
SAMPLE_RATE = 22050
DURATION = 5.0
VIRUFY_DIR = Path("Virufy-Data")

# Feature set configurations (same as Coswara)
FEATURE_SETS = {
    'baseline': {'dim': 25, 'cache_suffix': 'baseline'},
    'flatness': {'dim': 26, 'cache_suffix': 'flatness'},
    'contrast': {'dim': 32, 'cache_suffix': 'contrast'},
    'full':     {'dim': 33, 'cache_suffix': 'full'},
    'delta':    {'dim': 45, 'cache_suffix': 'delta'},
    'delta_plus': {'dim': 47, 'cache_suffix': 'delta_plus'},  # delta + kurtosis/skewness
    'enhanced': {'dim': 54, 'cache_suffix': 'enhanced'},  # Gemini recommended
}


def get_label(pcr_result: str) -> Optional[int]:
    """Convert PCR test result to binary label."""
    if pd.isna(pcr_result):
        return None
    
    pcr_result = str(pcr_result).lower().strip()
    
    if pcr_result in ['positive', 'pos', '1', 'covid-19 positive']:
        return 1
    elif pcr_result in ['negative', 'neg', '0', 'covid-19 negative']:
        return 0
    else:
        return None


def extract_summary_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 33 summary features from audio (FULL feature set)."""
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
    contrast_means = [np.mean(band) for band in spectral_contrast]
    spectral_flatness = np.mean(librosa.feature.spectral_flatness(y=y))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    features = (
        [rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] +
        contrast_means + [spectral_flatness] + mfcc_means
    )
    return np.array(features, dtype=np.float32)


def extract_baseline_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 25 baseline features (best generalization)."""
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    features = [rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] + mfcc_means
    return np.array(features, dtype=np.float32)


def extract_flatness_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 26 features: baseline + Spectral Flatness."""
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    spectral_flatness = np.mean(librosa.feature.spectral_flatness(y=y))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    features = (
        [rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] +
        [spectral_flatness] + mfcc_means
    )
    return np.array(features, dtype=np.float32)


def extract_contrast_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 32 features: baseline + Spectral Contrast (7)."""
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
    contrast_means = [np.mean(band) for band in spectral_contrast]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    features = (
        [rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] +
        contrast_means + mfcc_means
    )
    return np.array(features, dtype=np.float32)


def extract_delta_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 45 features: baseline + MFCC Delta (temporal dynamics)."""
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta_means = [np.mean(d) for d in mfcc_delta]
    
    features = (
        [rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] +
        mfcc_means + mfcc_delta_means
    )
    return np.array(features, dtype=np.float32)


def extract_delta_plus_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 47 features: delta + kurtosis/skewness.
    
    This keeps the winning delta configuration (20 MFCCs + 20 deltas)
    and adds kurtosis/skewness for impulsive cough detection.
    """
    from scipy.stats import kurtosis, skew
    
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta_means = [np.mean(d) for d in mfcc_delta]
    
    # Statistical moments for impulsive sound detection (2)
    audio_kurtosis = kurtosis(y)
    audio_skewness = skew(y)
    if np.isnan(audio_kurtosis):
        audio_kurtosis = 0.0
    if np.isnan(audio_skewness):
        audio_skewness = 0.0
    
    features = (
        [rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] +
        mfcc_means + mfcc_delta_means +
        [audio_kurtosis, audio_skewness]
    )
    return np.array(features, dtype=np.float32)


def extract_enhanced_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 54 enhanced features (Gemini recommendation).
    
    Includes statistical moments (kurtosis, skewness) for impulsive sound detection.
    """
    from scipy.stats import kurtosis, skew
    
    # Basic spectral features (5)
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    
    # Spectral Contrast (7)
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
    contrast_means = [np.mean(band) for band in spectral_contrast]
    
    # Spectral Flatness (1)
    spectral_flatness = np.mean(librosa.feature.spectral_flatness(y=y))
    
    # Statistical moments (2) - Handle NaN values
    audio_kurtosis = kurtosis(y)
    audio_skewness = skew(y)
    if np.isnan(audio_kurtosis):
        audio_kurtosis = 0.0
    if np.isnan(audio_skewness):
        audio_skewness = 0.0
    
    # MFCCs (13)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    # MFCC Delta (13)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta_means = [np.mean(d) for d in mfcc_delta]
    
    # MFCC Delta-Delta (13)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    mfcc_delta2_means = [np.mean(d) for d in mfcc_delta2]
    
    features = (
        [rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] +
        contrast_means + [spectral_flatness] +
        [audio_kurtosis, audio_skewness] +
        mfcc_means + mfcc_delta_means + mfcc_delta2_means
    )
    return np.array(features, dtype=np.float32)


def get_feature_extractor(feature_set: str):
    """Get the appropriate feature extractor function."""
    extractors = {
        'baseline': extract_baseline_features,
        'flatness': extract_flatness_features,
        'contrast': extract_contrast_features,
        'full': extract_summary_features,
        'delta': extract_delta_features,
        'delta_plus': extract_delta_plus_features,
        'enhanced': extract_enhanced_features,
    }
    return extractors.get(feature_set, extract_baseline_features)


def find_audio_files(data_dir: Path) -> list:
    """Find all audio files in Virufy dataset structure."""
    audio_files = []
    
    # Look for audio files in various possible locations
    patterns = [
        "**/*.wav",
        "**/*.ogg", 
        "**/*.webm",
        "**/*.mp3",
        "**/*.flac"
    ]
    
    for pattern in patterns:
        audio_files.extend(data_dir.glob(pattern))
    
    return audio_files


def process_single_sample(args: Tuple[Path, int, Path, bool, str]) -> Tuple[str, bool]:
    """Process a single audio sample (for multiprocessing).
    
    Args:
        args: Tuple of (audio_path, label, cache_dir, use_preprocessing, feature_set)
        
    Returns:
        Tuple of (sample_id, success)
    """
    audio_path, label, cache_dir, use_preprocessing, feature_set = args
    sample_id = audio_path.stem
    cache_file = cache_dir / f"{sample_id}.npz"
    
    # Skip if already processed
    if cache_file.exists():
        return sample_id, True
    
    try:
        # Load audio
        y, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, duration=DURATION, mono=True)
        
        if len(y) < sr * 0.1:  # Skip very short audio (< 0.1 sec)
            return sample_id, False
        
        # Apply audio preprocessing if enabled
        if use_preprocessing:
            try:
                from audio_utils import AudioPreprocessor
                audio_preprocessor = AudioPreprocessor(
                    target_sr=SAMPLE_RATE,
                    target_duration=DURATION,
                    trim_silence=True,
                    normalize=True,
                    reduce_noise=True
                )
                y = audio_preprocessor.process(y, sr)
            except ImportError:
                pass
        
        # Get feature extractor and extract features
        feature_extractor = get_feature_extractor(feature_set)
        features = feature_extractor(y, sr)
        
        # Save features
        np.savez(
            cache_file,
            label=label,
            sample_id=sample_id,
            cough=features  # Store as 'cough' for compatibility
        )
        return sample_id, True
        
    except Exception as e:
        return sample_id, False


def preprocess_virufy(data_dir: Path = VIRUFY_DIR, cache_dir: Path = None, 
                      num_workers: int = None, feature_set: str = 'baseline',
                      use_preprocess: bool = True):
    """Extract features from all Virufy audio files and cache them.
    
    Virufy segmented structure:
        clinical/segmented/pos/*.mp3  -> label 1
        clinical/segmented/neg/*.mp3  -> label 0
        
    Args:
        data_dir: Path to Virufy-Data folder
        cache_dir: Path to cache directory (auto-set based on feature_set if None)
        num_workers: Number of parallel workers (None = auto)
        feature_set: Feature set to use
        use_preprocess: Whether to apply audio preprocessing (default: True)
    """
    # Determine number of workers
    if num_workers is None:
        num_workers = max(1, mp.cpu_count() - 1)
    
    # Set cache directory based on feature set and preprocessing
    if cache_dir is None:
        cache_suffix = FEATURE_SETS[feature_set]['cache_suffix']
        if use_preprocess:
            cache_dir = Path(f"cached_features/virufy_{cache_suffix}")
        else:
            cache_dir = Path(f"cached_features/virufy_{cache_suffix}_raw")
    
    feature_dim = FEATURE_SETS[feature_set]['dim']
    preprocess_status = "ENABLED" if use_preprocess else "DISABLED"
    
    print(f"Cache directory: {cache_dir}")
    print(f"Feature set: {feature_set} ({feature_dim} dim)")
    print(f"Audio preprocessing: {preprocess_status}")
    print(f"Workers: {num_workers}")
    
    # Check audio preprocessor availability if preprocessing is enabled
    use_preprocessing = use_preprocess
    if use_preprocess:
        try:
            from audio_utils import AudioPreprocessor
            print("  - noise reduction, normalization, trimming")
        except ImportError:
            print("WARNING: audio_utils.py not found, falling back to raw audio")
            use_preprocessing = False
    else:
        print("  - Using raw audio (no preprocessing)")
    
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Find segmented audio directories
    clinical_dir = data_dir / 'clinical'
    segmented_dir = clinical_dir / 'segmented'
    
    if not segmented_dir.exists():
        print(f"ERROR: Segmented directory not found at {segmented_dir}")
        return
    
    pos_dir = segmented_dir / 'pos'
    neg_dir = segmented_dir / 'neg'
    
    print(f"Looking for audio in:")
    print(f"  Positive: {pos_dir}")
    print(f"  Negative: {neg_dir}")
    
    # Collect all audio files with labels
    audio_samples = []
    
    # Positive samples (COVID)
    if pos_dir.exists():
        for audio_file in pos_dir.glob("*.mp3"):
            audio_samples.append((audio_file, 1))
        for audio_file in pos_dir.glob("*.wav"):
            audio_samples.append((audio_file, 1))
    
    # Negative samples (Healthy)
    if neg_dir.exists():
        for audio_file in neg_dir.glob("*.mp3"):
            audio_samples.append((audio_file, 0))
        for audio_file in neg_dir.glob("*.wav"):
            audio_samples.append((audio_file, 0))
    
    print(f"\nFound {len(audio_samples)} audio files")
    pos_count = sum(1 for _, label in audio_samples if label == 1)
    neg_count = sum(1 for _, label in audio_samples if label == 0)
    print(f"  Positive (COVID): {pos_count}")
    print(f"  Negative (Healthy): {neg_count}")
    
    if not audio_samples:
        print("ERROR: No audio files found!")
        return
    
    # Prepare tasks for parallel processing (include feature_set)
    tasks = [(audio_path, label, cache_dir, use_preprocessing, feature_set) 
             for audio_path, label in audio_samples]
    
    # Process in parallel (or sequential if workers=1)
    processed = 0
    skipped = 0
    
    if num_workers > 1:
        with mp.Pool(processes=num_workers) as pool:
            results = list(tqdm(
                pool.imap(process_single_sample, tasks),
                total=len(tasks),
                desc="Extracting features"
            ))
    else:
        results = []
        for task in tqdm(tasks, desc="Extracting features"):
            results.append(process_single_sample(task))
    
    # Count results
    for sample_id, success in results:
        if success:
            processed += 1
        else:
            skipped += 1
    
    print(f"\nProcessing complete!")
    print(f"  Processed: {processed}")
    print(f"  Skipped: {skipped}")
    print(f"  Cache directory: {cache_dir}")
    
    # Create index file for fast loading
    create_index(cache_dir)


def create_index(cache_dir: Path):
    """Create an index of all cached files for fast loading."""
    
    files = list(cache_dir.glob("*.npz"))
    
    index = {
        'sample_ids': [],
        'labels': [],
        'available_sounds': []
    }
    
    for f in tqdm(files, desc="Creating index"):
        if f.name == '_index.npz':
            continue
            
        data = np.load(f, allow_pickle=True)
        
        sample_id = str(data['sample_id']) if 'sample_id' in data.files else f.stem
        index['sample_ids'].append(sample_id)
        index['labels'].append(int(data['label']))
        
        # Get available sound types (for Virufy, it's just 'cough')
        sounds = [k for k in data.files if k not in ['label', 'sample_id', 'user_id']]
        index['available_sounds'].append(sounds)
    
    # Save index
    np.savez(
        cache_dir / '_index.npz',
        user_ids=np.array(index['sample_ids']),  # Keep 'user_ids' for compatibility with train.py
        labels=np.array(index['labels']),
        available_sounds=np.array(index['available_sounds'], dtype=object)
    )
    
    # Summary statistics
    print(f"\nIndex created: {len(index['sample_ids'])} samples")
    print(f"  Positive: {sum(index['labels'])}")
    print(f"  Negative: {len(index['labels']) - sum(index['labels'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Preprocess Virufy dataset')
    parser.add_argument('--data_dir', type=str, default='Virufy-Data')
    parser.add_argument('--cache_dir', type=str, default=None)
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of parallel workers (default: auto)')
    parser.add_argument('--feature_set', type=str, default='baseline',
                        choices=['baseline', 'flatness', 'contrast', 'full', 'delta', 'delta_plus', 'enhanced'],
                        help='Feature set: baseline(25), flatness(26), contrast(32), full(33), delta(45), delta_plus(47), enhanced(54)')
    parser.add_argument('--no_preprocess', action='store_true',
                        help='Disable audio preprocessing (use raw audio)')
    
    args = parser.parse_args()
    
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    
    preprocess_virufy(
        Path(args.data_dir), 
        cache_dir, 
        num_workers=args.workers,
        feature_set=args.feature_set,
        use_preprocess=not args.no_preprocess
    )
