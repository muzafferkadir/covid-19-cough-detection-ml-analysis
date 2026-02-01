"""
COVID-19 Detection - Feature Extraction from Coswara Dataset
Extracts audio features with preprocessing. Multiple feature sets available.

Usage:
    python preprocess.py                              # Default (25-dim baseline)
    python preprocess.py --feature_set baseline       # 25-dim (best generalization)
    python preprocess.py --feature_set delta          # 45-dim (+MFCC Delta)
    python preprocess.py --no_preprocess              # Skip audio preprocessing (raw audio)
    python preprocess.py --workers 8                  # Use 8 workers
    
Feature Sets:
    baseline: 5 spectral + 20 MFCCs = 25 dim (Virufy AUC: 0.726)
    flatness: baseline + Spectral Flatness = 26 dim
    contrast: baseline + Spectral Contrast (7) = 32 dim
    full:     baseline + Contrast + Flatness = 33 dim
    delta:    baseline + MFCC Delta (20) = 45 dim
    
Audio Preprocessing (default ON, use --no_preprocess to disable):
    Trim silence, bandpass filter, spectral noise reduction, normalize
"""

import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from tqdm import tqdm
from typing import Optional, Tuple, Dict, Any
import argparse
import multiprocessing as mp
from functools import partial
import warnings
warnings.filterwarnings('ignore')

# Parameters
SAMPLE_RATE = 22050
DURATION = 5.0
COSWARA_DIR = Path("Coswara-Data")

# Feature set configurations
FEATURE_SETS = {
    'baseline': {'dim': 25, 'cache_suffix': 'baseline'},
    'flatness': {'dim': 26, 'cache_suffix': 'flatness'},
    'contrast': {'dim': 32, 'cache_suffix': 'contrast'},
    'full':     {'dim': 33, 'cache_suffix': 'full'},
    'delta':    {'dim': 45, 'cache_suffix': 'delta'},
    'enhanced': {'dim': 54, 'cache_suffix': 'enhanced'},  # Gemini recommended
    'delta_plus': {'dim': 47, 'cache_suffix': 'delta_plus'},  # delta + kurtosis/skewness
}

# All available sound types in Coswara
SOUND_TYPES = [
    'cough-heavy', 'cough-shallow', 
    'breathing-deep', 'breathing-shallow',
    'vowel-a', 'vowel-e', 'vowel-o',
    'counting-normal', 'counting-fast'
]


def get_label(covid_status: str) -> Optional[int]:
    """Convert covid_status to binary label."""
    positive_statuses = ['positive_mild', 'positive_moderate', 'positive_asymp']
    negative_statuses = ['healthy']
    
    if covid_status in positive_statuses:
        return 1
    elif covid_status in negative_statuses:
        return 0
    else:
        return None


def extract_summary_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 33 summary features from audio (FULL feature set).
    
    Features:
        - Basic spectral (5): RMS, Centroid, Bandwidth, Rolloff, ZCR
        - Spectral Contrast (7): Peak-valley differences in 7 frequency bands
        - Spectral Flatness (1): Tonality vs noise measure
        - MFCCs (20): Mel-frequency cepstral coefficients
    """
    # Basic spectral features (5)
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    
    # Spectral Contrast (7) - COVID-19 specific, captures peak/valley differences
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
    contrast_means = [np.mean(band) for band in spectral_contrast]  # 7 values (6 bands + 1 valley)
    
    # Spectral Flatness (1) - distinguishes tonal vs noise-like sounds
    spectral_flatness = np.mean(librosa.feature.spectral_flatness(y=y))
    
    # MFCCs (20)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    features = (
        [rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] +  # 5
        contrast_means +  # 7
        [spectral_flatness] +  # 1
        mfcc_means  # 20
    )  # Total: 33
    
    return np.array(features, dtype=np.float32)


def extract_baseline_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 25 baseline features (best generalization so far).
    
    Features: 5 spectral + 20 MFCCs = 25 dim
    """
    # Basic spectral features (5)
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    
    # MFCCs (20)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    features = [rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] + mfcc_means
    return np.array(features, dtype=np.float32)


def extract_flatness_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 26 features: baseline + Spectral Flatness."""
    # Basic spectral features (5)
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    
    # Spectral Flatness (1)
    spectral_flatness = np.mean(librosa.feature.spectral_flatness(y=y))
    
    # MFCCs (20)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    features = (
        [rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] +
        [spectral_flatness] +
        mfcc_means
    )
    return np.array(features, dtype=np.float32)


def extract_contrast_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 32 features: baseline + Spectral Contrast (7)."""
    # Basic spectral features (5)
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    
    # Spectral Contrast (7)
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
    contrast_means = [np.mean(band) for band in spectral_contrast]
    
    # MFCCs (20)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    features = (
        [rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] +
        contrast_means +
        mfcc_means
    )
    return np.array(features, dtype=np.float32)


def extract_delta_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 45 features: baseline + MFCC Delta (temporal dynamics).
    
    Features: 5 spectral + 20 MFCCs + 20 MFCC Deltas = 45 dim
    MFCC Delta captures temporal changes in cough patterns.
    """
    # Basic spectral features (5)
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    
    # MFCCs (20)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    # MFCC Delta (20) - temporal dynamics
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta_means = [np.mean(d) for d in mfcc_delta]
    
    features = (
        [rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] +
        mfcc_means +
        mfcc_delta_means
    )
    return np.array(features, dtype=np.float32)


def extract_delta_plus_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 47 features: delta + kurtosis/skewness.
    
    This keeps the winning delta configuration (20 MFCCs + 20 deltas)
    and adds kurtosis/skewness for impulsive cough detection.
    
    Features: 5 spectral + 20 MFCCs + 20 MFCC Deltas + 2 stats = 47 dim
    """
    from scipy.stats import kurtosis, skew
    
    # Basic spectral features (5)
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    
    # MFCCs (20)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    # MFCC Delta (20) - temporal dynamics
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
        mfcc_means +
        mfcc_delta_means +
        [audio_kurtosis, audio_skewness]
    )
    return np.array(features, dtype=np.float32)


def extract_enhanced_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 54 enhanced features (Gemini recommendation).
    
    Includes statistical moments (kurtosis, skewness) for impulsive sound detection.
    
    Features:
        - Basic spectral (5): RMS, Centroid, Bandwidth, Rolloff, ZCR
        - Spectral Contrast (7): Peak-valley differences in 7 frequency bands
        - Spectral Flatness (1): Tonality vs noise measure
        - Kurtosis (1): Impulsiveness of audio signal
        - Skewness (1): Asymmetry of amplitude distribution
        - MFCCs (13): Mel-frequency cepstral coefficients
        - MFCC Delta (13): First derivative - temporal dynamics
        - MFCC Delta-Delta (13): Second derivative - acceleration
    Total: 54 dimensions
    """
    from scipy.stats import kurtosis, skew
    
    # Basic spectral features (5)
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    
    # Spectral Contrast (7) - captures texture differences
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
    contrast_means = [np.mean(band) for band in spectral_contrast]
    
    # Spectral Flatness (1)
    spectral_flatness = np.mean(librosa.feature.spectral_flatness(y=y))
    
    # Statistical moments for impulsive sound detection (2)
    # Handle NaN values by replacing with 0
    audio_kurtosis = kurtosis(y)
    audio_skewness = skew(y)
    if np.isnan(audio_kurtosis):
        audio_kurtosis = 0.0
    if np.isnan(audio_skewness):
        audio_skewness = 0.0
    
    # MFCCs (13)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    # MFCC Delta (13) - temporal dynamics
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta_means = [np.mean(d) for d in mfcc_delta]
    
    # MFCC Delta-Delta (13) - acceleration (second derivative)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    mfcc_delta2_means = [np.mean(d) for d in mfcc_delta2]
    
    features = (
        [rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] +  # 5
        contrast_means +  # 7
        [spectral_flatness] +  # 1
        [audio_kurtosis, audio_skewness] +  # 2
        mfcc_means +  # 13
        mfcc_delta_means +  # 13
        mfcc_delta2_means  # 13
    )  # Total: 54
    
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


def process_single_user(args: Tuple[str, int, Path, Path, str, bool]) -> Tuple[str, bool]:
    """Process a single user's audio files (for multiprocessing).
    
    Args:
        args: Tuple of (user_id, label, user_folder, cache_dir, feature_set, use_preprocess)
    
    Returns:
        Tuple of (user_id, success_flag)
    """
    user_id, label, user_folder, cache_dir, feature_set, use_preprocess = args
    
    # Check if already processed
    cache_file = cache_dir / f"{user_id}.npz"
    if cache_file.exists():
        return (user_id, True)
    
    # Get the feature extractor for this feature set
    feature_extractor = get_feature_extractor(feature_set)
    
    # Initialize audio preprocessor (per-process) if enabled
    audio_preprocessor = None
    if use_preprocess:
        try:
            from audio_utils import AudioPreprocessor
            audio_preprocessor = AudioPreprocessor(
                target_sr=SAMPLE_RATE,
                target_duration=DURATION,
                trim_silence=True,
                normalize=True,
                reduce_noise=True
            )
        except ImportError:
            pass
    
    # Extract features for each sound type
    user_features = {}
    
    for sound_type in SOUND_TYPES:
        audio_path = user_folder / f"{sound_type}.wav"
        
        if not audio_path.exists():
            continue
        
        try:
            y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
            
            if len(y) < sr * 0.5:  # Skip very short audio (< 0.5 sec)
                continue
            
            # Apply audio preprocessing if available
            if audio_preprocessor is not None:
                try:
                    y = audio_preprocessor.process(y, sr)
                except Exception:
                    pass
            
            features = feature_extractor(y, sr)
            user_features[sound_type] = features
            
        except Exception:
            continue
    
    # Save if we have at least one sound type
    if user_features:
        np.savez(
            cache_file,
            label=label,
            user_id=user_id,
            **user_features
        )
        return (user_id, True)
    
    return (user_id, False)


def preprocess_coswara(data_dir: Path = COSWARA_DIR, cache_dir: Path = None, 
                       num_workers: int = None, feature_set: str = 'baseline',
                       use_preprocess: bool = True):
    """Extract features from all Coswara audio files and cache them.
    
    Args:
        data_dir: Path to Coswara-Data folder
        cache_dir: Path to cache directory (auto-set based on feature_set if None)
        num_workers: Number of parallel workers (default: CPU count)
        feature_set: Feature set to use ('baseline', 'flatness', 'contrast', 'full', 'delta')
        use_preprocess: Whether to apply audio preprocessing (default: True)
    """
    if num_workers is None:
        num_workers = mp.cpu_count()
    
    # Set cache directory based on feature set and preprocessing
    if cache_dir is None:
        cache_suffix = FEATURE_SETS[feature_set]['cache_suffix']
        if use_preprocess:
            cache_dir = Path(f"cached_features/coswara_{cache_suffix}")
        else:
            cache_dir = Path(f"cached_features/coswara_{cache_suffix}_raw")
    
    feature_dim = FEATURE_SETS[feature_set]['dim']
    preprocess_status = "ENABLED" if use_preprocess else "DISABLED"
    
    print(f"Cache directory: {cache_dir}")
    print(f"Feature set: {feature_set} ({feature_dim} dim)")
    print(f"Audio preprocessing: {preprocess_status}")
    print(f"Workers: {num_workers}")
    
    # Check audio preprocessor availability
    if use_preprocess:
        try:
            from audio_utils import AudioPreprocessor
            print("  - noise reduction, normalization, trimming")
        except ImportError:
            print("WARNING: audio_utils.py not found, falling back to raw audio")
    else:
        print("  - Using raw audio (no preprocessing)")
    
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Load metadata
    metadata_path = data_dir / 'combined_data.csv'
    df = pd.read_csv(metadata_path)
    print(f"Loaded metadata: {len(df)} records")
    
    # Add binary label
    df['label'] = df['covid_status'].apply(get_label)
    df_filtered = df.dropna(subset=['label'])
    df_filtered = df_filtered.copy()
    df_filtered['label'] = df_filtered['label'].astype(int)
    
    print(f"After filtering: {len(df_filtered)} records")
    print(f"  Positive (COVID): {df_filtered['label'].sum()}")
    print(f"  Negative (Healthy): {len(df_filtered) - df_filtered['label'].sum()}")
    
    # Build user folder cache
    extracted_dir = data_dir / 'Extracted_data'
    user_folders = {}
    for date_folder in extracted_dir.iterdir():
        if date_folder.is_dir():
            for user_folder in date_folder.iterdir():
                if user_folder.is_dir():
                    user_folders[user_folder.name] = user_folder
    print(f"Found {len(user_folders)} user folders")
    
    # Prepare tasks (include feature_set and use_preprocess for multiprocessing)
    tasks = []
    for _, row in df_filtered.iterrows():
        user_id = row['id']
        label = int(row['label'])
        user_folder = user_folders.get(user_id)
        
        if user_folder is not None:
            tasks.append((user_id, label, user_folder, cache_dir, feature_set, use_preprocess))
    
    print(f"Tasks to process: {len(tasks)}")
    
    # Process in parallel
    processed = 0
    skipped = 0
    
    if num_workers > 1:
        # Parallel processing
        with mp.Pool(processes=num_workers) as pool:
            results = list(tqdm(
                pool.imap(process_single_user, tasks),
                total=len(tasks),
                desc="Extracting features"
            ))
        
        for user_id, success in results:
            if success:
                processed += 1
            else:
                skipped += 1
    else:
        # Single-threaded processing
        for task in tqdm(tasks, desc="Extracting features"):
            user_id, success = process_single_user(task)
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
        'user_ids': [],
        'labels': [],
        'available_sounds': []
    }
    
    for f in tqdm(files, desc="Creating index"):
        if f.name == '_index.npz':
            continue
            
        data = np.load(f, allow_pickle=True)
        index['user_ids'].append(str(data['user_id']))
        index['labels'].append(int(data['label']))
        
        # Get available sound types
        sounds = [k for k in data.files if k not in ['label', 'user_id']]
        index['available_sounds'].append(sounds)
    
    # Save index
    np.savez(
        cache_dir / '_index.npz',
        user_ids=np.array(index['user_ids']),
        labels=np.array(index['labels']),
        available_sounds=np.array(index['available_sounds'], dtype=object)
    )
    
    # Summary statistics
    print(f"\nIndex created: {len(index['user_ids'])} users")
    print(f"  Positive: {sum(index['labels'])}")
    print(f"  Negative: {len(index['labels']) - sum(index['labels'])}")
    
    # Count sound availability
    sound_counts = {s: 0 for s in SOUND_TYPES}
    for sounds in index['available_sounds']:
        for s in sounds:
            if s in sound_counts:
                sound_counts[s] += 1
    
    print(f"\nSound availability:")
    for s, count in sound_counts.items():
        print(f"  {s}: {count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Preprocess Coswara dataset')
    parser.add_argument('--data_dir', type=str, default='Coswara-Data')
    parser.add_argument('--cache_dir', type=str, default=None)
    parser.add_argument('--workers', type=int, default=None, 
                        help='Number of parallel workers (default: CPU count)')
    parser.add_argument('--feature_set', type=str, default='baseline',
                        choices=['baseline', 'flatness', 'contrast', 'full', 'delta', 'delta_plus', 'enhanced'],
                        help='Feature set: baseline(25), flatness(26), contrast(32), full(33), delta(45), delta_plus(47), enhanced(54)')
    parser.add_argument('--no_preprocess', action='store_true',
                        help='Disable audio preprocessing (use raw audio)')
    
    args = parser.parse_args()
    
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    
    preprocess_coswara(
        Path(args.data_dir), 
        cache_dir, 
        num_workers=args.workers,
        feature_set=args.feature_set,
        use_preprocess=not args.no_preprocess
    )
