"""
COVID-19 Detection - Mel Spectrogram Extraction
Extracts mel spectrograms for 2D CNN models (ResNet, EfficientNet, etc.)

Usage:
    python preprocess_mel.py                    # Coswara raw
    python preprocess_mel.py --clean            # Coswara with audio preprocessing
    python preprocess_mel.py --dataset virufy   # Virufy
    python preprocess_mel.py --dataset both     # Both datasets
    python preprocess_mel.py --workers 8        # Use 8 parallel workers
"""

import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from tqdm import tqdm
from typing import Optional, Dict, Any
import argparse
import multiprocessing as mp
import warnings
warnings.filterwarnings('ignore')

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
COSWARA_SOUNDS = ['cough-heavy']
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
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, 
        n_mels=N_MELS, 
        hop_length=HOP_LENGTH,
        n_fft=N_FFT
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
    return mel_spec_norm.astype(np.float32)


def pad_or_truncate_spectrogram(spec: np.ndarray, target_width: int = 216) -> np.ndarray:
    """Pad or truncate spectrogram to fixed width."""
    current_width = spec.shape[1]
    
    if current_width < target_width:
        pad_width = target_width - current_width
        spec = np.pad(spec, ((0, 0), (0, pad_width)), mode='constant', constant_values=0)
    elif current_width > target_width:
        spec = spec[:, :target_width]
    
    return spec


def process_coswara_sample(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Process a single Coswara sample (for multiprocessing)."""
    user_id = task['user_id']
    label = task['label']
    user_folder = task['user_folder']
    cache_file = task['cache_file']
    use_clean = task['use_clean']
    
    if Path(cache_file).exists():
        return {'status': 'cached', 'user_id': user_id}
    
    audio_path = Path(user_folder) / "cough-heavy.wav"
    if not audio_path.exists():
        return None
    
    try:
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
        
        if len(y) < sr * 0.5:
            return None
        
        if use_clean:
            try:
                from audio_utils import AudioPreprocessor
                preprocessor = AudioPreprocessor(
                    target_sr=SAMPLE_RATE,
                    target_duration=DURATION,
                    trim_silence=True,
                    normalize=True,
                    reduce_noise=True
                )
                y = preprocessor.process(y, sr)
            except:
                pass
        
        mel_spec = extract_mel_spectrogram(y, sr)
        mel_spec = pad_or_truncate_spectrogram(mel_spec)
        
        np.savez(cache_file, mel=mel_spec, label=label, user_id=user_id)
        return {'status': 'processed', 'user_id': user_id, 'label': label}
        
    except Exception as e:
        return None


def process_virufy_sample(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Process a single Virufy sample (for multiprocessing)."""
    audio_path = task['audio_path']
    label = task['label']
    cache_file = task['cache_file']
    sample_id = task['sample_id']
    use_clean = task['use_clean']
    
    if Path(cache_file).exists():
        return {'status': 'cached', 'sample_id': sample_id}
    
    try:
        y, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, duration=DURATION, mono=True)
        
        if len(y) < sr * 0.1:
            return None
        
        if use_clean:
            try:
                from audio_utils import AudioPreprocessor
                preprocessor = AudioPreprocessor(
                    target_sr=SAMPLE_RATE,
                    target_duration=DURATION,
                    trim_silence=True,
                    normalize=True,
                    reduce_noise=True
                )
                y = preprocessor.process(y, sr)
            except:
                pass
        
        mel_spec = extract_mel_spectrogram(y, sr)
        mel_spec = pad_or_truncate_spectrogram(mel_spec)
        
        np.savez(cache_file, mel=mel_spec, label=label, sample_id=sample_id)
        return {'status': 'processed', 'sample_id': sample_id, 'label': label}
        
    except Exception as e:
        return None


def preprocess_coswara_mel(data_dir: Path = COSWARA_DIR, cache_dir: Path = CACHE_DIR_COSWARA_MEL,
                           use_clean: bool = False, num_workers: int = None):
    """Extract mel spectrograms from Coswara dataset with multiprocessing."""
    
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
    
    # Prepare tasks
    tasks = []
    for _, row in df_filtered.iterrows():
        user_id = row['id']
        label = int(row['label'])
        
        user_folder = user_folders.get(user_id)
        if user_folder is None:
            continue
        
        tasks.append({
            'user_id': user_id,
            'label': label,
            'user_folder': str(user_folder),
            'cache_file': str(cache_dir / f"{user_id}.npz"),
            'use_clean': use_clean
        })
    
    # Process with multiprocessing
    if num_workers is None:
        num_workers = max(1, mp.cpu_count() - 1)
    
    processed = 0
    skipped = 0
    
    if num_workers > 1:
        with mp.Pool(processes=num_workers) as pool:
            results = list(tqdm(
                pool.imap(process_coswara_sample, tasks),
                total=len(tasks),
                desc=f"Coswara mel ({num_workers} workers)"
            ))
    else:
        results = [process_coswara_sample(t) for t in tqdm(tasks, desc="Coswara mel")]
    
    for r in results:
        if r is not None:
            processed += 1
        else:
            skipped += 1
    
    print(f"Processed: {processed}, Skipped: {skipped}")
    create_index(cache_dir, "coswara")


def preprocess_virufy_mel(data_dir: Path = VIRUFY_DIR, cache_dir: Path = CACHE_DIR_VIRUFY_MEL,
                          use_clean: bool = False, num_workers: int = None):
    """Extract mel spectrograms from Virufy dataset with multiprocessing."""
    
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
    
    # Prepare tasks
    tasks = []
    for audio_path, label in audio_samples:
        sample_id = audio_path.stem
        tasks.append({
            'audio_path': str(audio_path),
            'label': label,
            'sample_id': sample_id,
            'cache_file': str(cache_dir / f"{sample_id}.npz"),
            'use_clean': use_clean
        })
    
    # Process with multiprocessing
    if num_workers is None:
        num_workers = max(1, mp.cpu_count() - 1)
    
    processed = 0
    skipped = 0
    
    if num_workers > 1:
        with mp.Pool(processes=num_workers) as pool:
            results = list(tqdm(
                pool.imap(process_virufy_sample, tasks),
                total=len(tasks),
                desc=f"Virufy mel ({num_workers} workers)"
            ))
    else:
        results = [process_virufy_sample(t) for t in tqdm(tasks, desc="Virufy mel")]
    
    for r in results:
        if r is not None:
            processed += 1
        else:
            skipped += 1
    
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
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of parallel workers (default: CPU count - 1)')
    
    args = parser.parse_args()
    
    mode = "CLEAN" if args.clean else "RAW"
    workers = args.workers if args.workers else max(1, mp.cpu_count() - 1)
    
    print(f"Audio preprocessing: {mode}")
    print(f"Mel spectrogram: {N_MELS} mels, {N_FFT} FFT, {HOP_LENGTH} hop")
    print(f"Workers: {workers}")
    print()
    
    if args.dataset in ['coswara', 'both']:
        cache = CACHE_DIR_COSWARA_MEL_CLEAN if args.clean else CACHE_DIR_COSWARA_MEL
        print(f"Coswara cache: {cache}")
        preprocess_coswara_mel(COSWARA_DIR, cache, use_clean=args.clean, num_workers=workers)
    
    if args.dataset in ['virufy', 'both']:
        cache = CACHE_DIR_VIRUFY_MEL_CLEAN if args.clean else CACHE_DIR_VIRUFY_MEL
        print(f"\nVirufy cache: {cache}")
        preprocess_virufy_mel(VIRUFY_DIR, cache, use_clean=args.clean, num_workers=workers)
    
    print("\nDone! Use train_mel.py to train with mel spectrograms.")
