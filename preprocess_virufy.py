"""
COVID-19 Detection - Feature Extraction from Virufy Dataset
Extracts 26-dimensional audio features and caches them for fast training.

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
    python preprocess_virufy.py                 # Raw features (default)
    python preprocess_virufy.py --clean         # With audio preprocessing
    python preprocess_virufy.py --data_dir path/to/data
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
VIRUFY_DIR = Path("Virufy-Data")
CACHE_DIR = Path("cached_features/virufy")
CACHE_DIR_CLEAN = Path("cached_features/virufy_clean")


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
    """Extract 26 summary features from audio (same as Coswara)."""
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


def preprocess_virufy(data_dir: Path = VIRUFY_DIR, cache_dir: Path = CACHE_DIR, 
                      use_clean: bool = False):
    """Extract features from all Virufy audio files and cache them.
    
    Virufy segmented structure:
        clinical/segmented/pos/*.mp3  -> label 1
        clinical/segmented/neg/*.mp3  -> label 0
        
    Args:
        data_dir: Path to Virufy-Data folder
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
    
    # Process each audio file
    processed = 0
    skipped = 0
    
    for audio_path, label in tqdm(audio_samples, desc="Extracting features"):
        sample_id = audio_path.stem
        
        # Check if already processed
        cache_file = cache_dir / f"{sample_id}.npz"
        if cache_file.exists():
            processed += 1
            continue
        
        try:
            # Load and process audio
            y, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, duration=DURATION, mono=True)
            
            if len(y) < sr * 0.1:  # Skip very short audio (< 0.1 sec)
                skipped += 1
                continue
            
            # Apply audio preprocessing if enabled
            if audio_preprocessor is not None:
                y = audio_preprocessor.process(y, sr)
            
            features = extract_summary_features(y, sr)
            
            # Save features
            np.savez(
                cache_file,
                label=label,
                sample_id=sample_id,
                cough=features  # Store as 'cough' for compatibility
            )
            processed += 1
            
        except Exception as e:
            print(f"\n  Warning: Could not process {audio_path.name}: {e}")
            skipped += 1
            continue
    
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
    
    preprocess_virufy(Path(args.data_dir), cache_dir, use_clean=args.clean)
