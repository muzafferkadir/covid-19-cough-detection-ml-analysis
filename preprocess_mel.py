"""
COVID-19 Detection - Mel Spectrogram Extraction
Extracts mel spectrograms for 2D CNN models (ResNet, EfficientNet, etc.)

Usage:
    python preprocess_mel.py                    # Coswara raw
    python preprocess_mel.py --clean            # Coswara with audio preprocessing
    python preprocess_mel.py --dataset virufy   # Virufy
    python preprocess_mel.py --dataset both     # Both datasets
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
N_MELS = 128
HOP_LENGTH = 512
N_FFT = 2048

# Directories
COSWARA_DIR = Path("Coswara-Data")
VIRUFY_DIR = Path("Virufy-Data")

CACHE_DIR_COSWARA_MEL = Path("cached_features/coswara_mel")
CACHE_DIR_COSWARA_MEL_CLEAN = Path("cached_features/coswara_mel_clean")
CACHE_DIR_VIRUFY_MEL = Path("cached_features/virufy_mel")
CACHE_DIR_VIRUFY_MEL_CLEAN = Path("cached_features/virufy_mel_clean")

# Sound types
COSWARA_SOUNDS = ['cough-heavy']  # Focus on cough-heavy only for speed
VIRUFY_SOUNDS = ['cough']


def get_coswara_label(covid_status: str) -> Optional[int]:
    """Convert covid_status to binary label."""
    positive_statuses = ['positive_mild', 'positive_moderate', 'positive_asymp']
    negative_statuses = ['healthy']
    
    if covid_status in positive_statuses:
        return 1
    elif covid_status in negative_statuses:
        return 0
    return None


def extract_mel_spectrogram(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract mel spectrogram from audio.
    
    Returns:
        Mel spectrogram of shape (n_mels, time_frames) normalized to [0, 1]
    """
    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, 
        n_mels=N_MELS, 
        hop_length=HOP_LENGTH,
        n_fft=N_FFT
    )
    
    # Convert to log scale (dB)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Normalize to [0, 1]
    mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
    
    return mel_spec_norm.astype(np.float32)


def pad_or_truncate_spectrogram(spec: np.ndarray, target_width: int = 216) -> np.ndarray:
    """Pad or truncate spectrogram to fixed width.
    
    Args:
        spec: Mel spectrogram of shape (n_mels, time_frames)
        target_width: Target number of time frames (216 = ~5s at hop_length=512, sr=22050)
    
    Returns:
        Spectrogram of shape (n_mels, target_width)
    """
    current_width = spec.shape[1]
    
    if current_width < target_width:
        # Pad with zeros
        pad_width = target_width - current_width
        spec = np.pad(spec, ((0, 0), (0, pad_width)), mode='constant', constant_values=0)
    elif current_width > target_width:
        # Truncate
        spec = spec[:, :target_width]
    
    return spec


def preprocess_coswara_mel(data_dir: Path = COSWARA_DIR, cache_dir: Path = CACHE_DIR_COSWARA_MEL,
                           use_clean: bool = False):
    """Extract mel spectrograms from Coswara dataset."""
    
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
            print("Audio preprocessing ENABLED")
        except ImportError:
            print("WARNING: audio_utils.py not found, using raw audio")
            use_clean = False
    
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Load metadata
    metadata_path = data_dir / 'combined_data.csv'
    df = pd.read_csv(metadata_path)
    
    df['label'] = df['covid_status'].apply(get_coswara_label)
    df_filtered = df.dropna(subset=['label'])
    df_filtered = df_filtered.copy()
    df_filtered['label'] = df_filtered['label'].astype(int)
    
    print(f"Coswara samples: {len(df_filtered)} (pos: {df_filtered['label'].sum()})")
    
    # Build user folder cache
    extracted_dir = data_dir / 'Extracted_data'
    user_folders = {}
    for date_folder in extracted_dir.iterdir():
        if date_folder.is_dir():
            for user_folder in date_folder.iterdir():
                if user_folder.is_dir():
                    user_folders[user_folder.name] = user_folder
    
    # Process each user
    processed = 0
    skipped = 0
    
    for _, row in tqdm(df_filtered.iterrows(), total=len(df_filtered), desc="Coswara mel"):
        user_id = row['id']
        label = int(row['label'])
        
        user_folder = user_folders.get(user_id)
        if user_folder is None:
            skipped += 1
            continue
        
        cache_file = cache_dir / f"{user_id}.npz"
        if cache_file.exists():
            processed += 1
            continue
        
        # Extract mel spectrogram for cough-heavy
        audio_path = user_folder / "cough-heavy.wav"
        if not audio_path.exists():
            skipped += 1
            continue
        
        try:
            y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
            
            if len(y) < sr * 0.5:
                skipped += 1
                continue
            
            if audio_preprocessor is not None:
                try:
                    y = audio_preprocessor.process(y, sr)
                except:
                    pass
            
            mel_spec = extract_mel_spectrogram(y, sr)
            mel_spec = pad_or_truncate_spectrogram(mel_spec)
            
            np.savez(cache_file, mel=mel_spec, label=label, user_id=user_id)
            processed += 1
            
        except Exception as e:
            skipped += 1
            continue
    
    print(f"Processed: {processed}, Skipped: {skipped}")
    create_index(cache_dir, "coswara")


def preprocess_virufy_mel(data_dir: Path = VIRUFY_DIR, cache_dir: Path = CACHE_DIR_VIRUFY_MEL,
                          use_clean: bool = False):
    """Extract mel spectrograms from Virufy dataset."""
    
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
            print("Audio preprocessing ENABLED")
        except ImportError:
            use_clean = False
    
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Find audio files
    segmented_dir = data_dir / 'clinical' / 'segmented'
    pos_dir = segmented_dir / 'pos'
    neg_dir = segmented_dir / 'neg'
    
    audio_samples = []
    if pos_dir.exists():
        for f in pos_dir.glob("*.mp3"):
            audio_samples.append((f, 1))
        for f in pos_dir.glob("*.wav"):
            audio_samples.append((f, 1))
    if neg_dir.exists():
        for f in neg_dir.glob("*.mp3"):
            audio_samples.append((f, 0))
        for f in neg_dir.glob("*.wav"):
            audio_samples.append((f, 0))
    
    print(f"Virufy samples: {len(audio_samples)}")
    
    processed = 0
    skipped = 0
    
    for audio_path, label in tqdm(audio_samples, desc="Virufy mel"):
        sample_id = audio_path.stem
        cache_file = cache_dir / f"{sample_id}.npz"
        
        if cache_file.exists():
            processed += 1
            continue
        
        try:
            y, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, duration=DURATION, mono=True)
            
            if len(y) < sr * 0.1:
                skipped += 1
                continue
            
            if audio_preprocessor is not None:
                y = audio_preprocessor.process(y, sr)
            
            mel_spec = extract_mel_spectrogram(y, sr)
            mel_spec = pad_or_truncate_spectrogram(mel_spec)
            
            np.savez(cache_file, mel=mel_spec, label=label, sample_id=sample_id)
            processed += 1
            
        except Exception as e:
            skipped += 1
            continue
    
    print(f"Processed: {processed}, Skipped: {skipped}")
    create_index(cache_dir, "virufy")


def create_index(cache_dir: Path, dataset_name: str):
    """Create index file for fast loading."""
    files = list(cache_dir.glob("*.npz"))
    
    index = {'user_ids': [], 'labels': []}
    
    for f in tqdm(files, desc="Creating index"):
        if f.name == '_index.npz':
            continue
        data = np.load(f, allow_pickle=True)
        
        if 'user_id' in data.files:
            index['user_ids'].append(str(data['user_id']))
        elif 'sample_id' in data.files:
            index['user_ids'].append(str(data['sample_id']))
        else:
            index['user_ids'].append(f.stem)
        
        index['labels'].append(int(data['label']))
    
    np.savez(
        cache_dir / '_index.npz',
        user_ids=np.array(index['user_ids']),
        labels=np.array(index['labels'])
    )
    
    print(f"\n{dataset_name} index: {len(index['user_ids'])} samples")
    print(f"  Positive: {sum(index['labels'])}")
    print(f"  Negative: {len(index['labels']) - sum(index['labels'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Extract mel spectrograms')
    parser.add_argument('--dataset', choices=['coswara', 'virufy', 'both'], default='both')
    parser.add_argument('--clean', action='store_true', help='Apply audio preprocessing')
    
    args = parser.parse_args()
    
    mode = "CLEAN" if args.clean else "RAW"
    print(f"Audio preprocessing: {mode}")
    print(f"Mel spectrogram: {N_MELS} mels, {N_FFT} FFT, {HOP_LENGTH} hop")
    print()
    
    if args.dataset in ['coswara', 'both']:
        cache = CACHE_DIR_COSWARA_MEL_CLEAN if args.clean else CACHE_DIR_COSWARA_MEL
        print(f"Coswara cache: {cache}")
        preprocess_coswara_mel(COSWARA_DIR, cache, use_clean=args.clean)
    
    if args.dataset in ['virufy', 'both']:
        cache = CACHE_DIR_VIRUFY_MEL_CLEAN if args.clean else CACHE_DIR_VIRUFY_MEL
        print(f"\nVirufy cache: {cache}")
        preprocess_virufy_mel(VIRUFY_DIR, cache, use_clean=args.clean)
    
    print("\nDone! Use --use_mel flag in train.py to train with mel spectrograms.")
