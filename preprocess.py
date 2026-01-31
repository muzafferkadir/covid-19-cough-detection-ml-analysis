"""
COVID-19 Detection - Feature Extraction from Coswara Dataset
Extracts 26-dimensional audio features and caches them for fast training.

Usage:
    python preprocess.py                        # Raw features (default)
    python preprocess.py --clean                # With audio preprocessing
    python preprocess.py --data_dir path/to/data
    
Features extracted (26 per sound):
    - Chroma, RMS, Spectral Centroid, Bandwidth, Rolloff, ZCR
    - 20 MFCCs
    
Audio Preprocessing (--clean):
    Trim silence, bandpass filter, spectral noise reduction, normalize
"""

import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from tqdm import tqdm
from typing import Optional
import argparse

# Parameters
SAMPLE_RATE = 22050
DURATION = 5.0
COSWARA_DIR = Path("Coswara-Data")
CACHE_DIR = Path("cached_features/coswara")
CACHE_DIR_CLEAN = Path("cached_features/coswara_clean")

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
    """Extract 26 summary features from audio."""
    chroma_stft = np.mean(librosa.feature.chroma_stft(y=y, sr=sr))
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    features = [chroma_stft, rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] + mfcc_means
    return np.array(features, dtype=np.float32)


def preprocess_coswara(data_dir: Path = COSWARA_DIR, cache_dir: Path = CACHE_DIR, 
                       use_clean: bool = False):
    """Extract features from all Coswara audio files and cache them.
    
    Args:
        data_dir: Path to Coswara-Data folder
        cache_dir: Path to cache directory
        use_clean: If True, apply audio preprocessing (noise reduction, normalization, etc.)
    """
    
    # Import audio preprocessor if needed
    audio_preprocessor = None
    if use_clean:
        try:
            from audio_utils import AudioPreprocessor
            
            audio_preprocessor = AudioPreprocessor(
                target_sr=SAMPLE_RATE,
                target_duration=DURATION,
                trim_silence=True,
                normalize=True,
                reduce_noise=True
            )
            print("Audio preprocessing ENABLED (noise reduction, normalization, trimming)")
        except ImportError:
            print("WARNING: audio_utils.py not found, using raw audio")
            use_clean = False
    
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
    
    # Process each user
    processed = 0
    skipped = 0
    
    for _, row in tqdm(df_filtered.iterrows(), total=len(df_filtered), desc="Extracting features"):
        user_id = row['id']
        label = int(row['label'])
        
        user_folder = user_folders.get(user_id)
        if user_folder is None:
            skipped += 1
            continue
        
        # Check if already processed
        cache_file = cache_dir / f"{user_id}.npz"
        if cache_file.exists():
            processed += 1
            continue
        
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
                
                # Apply audio preprocessing if enabled
                if audio_preprocessor is not None:
                    try:
                        y = audio_preprocessor.process(y, sr)
                    except Exception as e:
                        # If preprocessing fails, use raw audio
                        pass
                
                features = extract_summary_features(y, sr)
                user_features[sound_type] = features
                
            except Exception as e:
                continue
        
        # Save if we have at least one sound type
        if user_features:
            np.savez(
                cache_file,
                label=label,
                user_id=user_id,
                **user_features
            )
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
    parser.add_argument('--cache_dir', type=str, default=None,
                        help='Cache directory (default: auto-select based on mode)')
    parser.add_argument('--clean', action='store_true',
                        help='Apply audio preprocessing (noise reduction, normalization, trimming)')
    
    args = parser.parse_args()
    
    # Determine cache directory
    if args.cache_dir:
        cache_dir = Path(args.cache_dir)
    elif args.clean:
        cache_dir = CACHE_DIR_CLEAN
    else:
        cache_dir = CACHE_DIR
    
    mode = "CLEAN" if args.clean else "RAW"
    print(f"Cache directory: {cache_dir}")
    print(f"Audio preprocessing: {mode}")
    
    preprocess_coswara(Path(args.data_dir), cache_dir, use_clean=args.clean)
