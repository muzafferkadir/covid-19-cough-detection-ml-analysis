"""
COVID-19 Cough Classification - Data Loader Module
Loads and processes the COUGHVID dataset for COVID-19 detection from cough sounds.
"""

import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List
from tqdm import tqdm
import librosa
import soundfile as sf
from sklearn.model_selection import train_test_split

# Dataset paths
DATASET_PATH = Path("coughvid_20211012")
# Supported audio formats (WebM requires FFmpeg in PATH)
SUPPORTED_FORMATS = ['.wav', '.ogg', '.webm']

def load_metadata(data_dir: Path = DATASET_PATH, limit: Optional[int] = None) -> pd.DataFrame:
    """
    Load all JSON metadata files and create a DataFrame.
    
    Args:
        data_dir: Path to the dataset directory
        limit: Optional limit on number of samples to load
        
    Returns:
        DataFrame with metadata and file paths
    """
    records = []
    json_files = list(data_dir.glob("*.json"))
    
    if limit:
        json_files = json_files[:limit]
    
    print(f"Loading metadata from {len(json_files)} files...")
    
    for json_path in tqdm(json_files, desc="Loading metadata"):
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Find corresponding audio file
            base_name = json_path.stem
            audio_path = None
            for ext in SUPPORTED_FORMATS:
                candidate = data_dir / f"{base_name}{ext}"
                if candidate.exists():
                    audio_path = str(candidate)
                    break
            
            if audio_path is None:
                continue
                
            data['uuid'] = base_name
            data['audio_path'] = audio_path
            records.append(data)
            
        except Exception as e:
            continue
    
    df = pd.DataFrame(records)
    print(f"Loaded {len(df)} valid samples")
    return df


def create_binary_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create binary COVID-19 labels from the status field.
    
    Labels:
        1 = COVID-19 positive
        0 = Healthy or symptomatic but not COVID
    """
    df = df.copy()
    
    # Check if 'status' column exists
    if 'status' not in df.columns:
        print("Warning: 'status' column not found, creating empty labels")
        df['label'] = 0
        return df
    
    # Binary classification: COVID-19 vs others
    df['label'] = (df['status'].str.lower() == 'covid-19').astype(int)
    
    # Print class distribution
    print("\nClass Distribution:")
    print(f"  COVID-19 Positive: {df['label'].sum()}")
    print(f"  Negative: {len(df) - df['label'].sum()}")
    
    return df


def load_audio(audio_path: str, sr: int = 22050, duration: float = 6.0) -> Optional[np.ndarray]:
    """
    Load an audio file and resample to target sample rate.
    
    Args:
        audio_path: Path to audio file
        sr: Target sample rate
        duration: Maximum duration in seconds
        
    Returns:
        Audio signal as numpy array or None if loading fails
    """
    try:
        # Use librosa to load (handles format conversion)
        y, _ = librosa.load(audio_path, sr=sr, duration=duration)
        
        # Pad or truncate to fixed length
        target_length = int(sr * duration)
        if len(y) < target_length:
            y = np.pad(y, (0, target_length - len(y)), mode='constant')
        else:
            y = y[:target_length]
            
        return y
        
    except Exception as e:
        return None


def prepare_dataset(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train, validation and test sets with stratification.
    
    Args:
        df: DataFrame with 'label' column
        test_size: Fraction for test set
        val_size: Fraction for validation set
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    # First split: separate test set
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df['label'],
        random_state=random_state
    )
    
    # Second split: separate validation from training
    val_fraction = val_size / (1 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_fraction,
        stratify=train_val_df['label'],
        random_state=random_state
    )
    
    print(f"\nDataset Split:")
    print(f"  Train: {len(train_df)} samples (COVID+: {train_df['label'].sum()})")
    print(f"  Val:   {len(val_df)} samples (COVID+: {val_df['label'].sum()})")  
    print(f"  Test:  {len(test_df)} samples (COVID+: {test_df['label'].sum()})")
    
    return train_df, val_df, test_df


def load_dataset(
    data_dir: Path = DATASET_PATH,
    limit: Optional[int] = None,
    min_cough_confidence: float = 0.8
) -> pd.DataFrame:
    """
    Main function to load and prepare the dataset.
    
    Args:
        data_dir: Path to dataset directory
        limit: Optional limit on samples
        min_cough_confidence: Minimum cough_detected score to include
        
    Returns:
        Prepared DataFrame with labels
    """
    # Load metadata
    df = load_metadata(data_dir, limit)
    
    # Filter by cough detection confidence
    if 'cough_detected' in df.columns:
        df['cough_detected'] = pd.to_numeric(df['cough_detected'], errors='coerce')
        initial_count = len(df)
        df = df[df['cough_detected'] >= min_cough_confidence]
        print(f"Filtered by cough confidence >= {min_cough_confidence}: {initial_count} -> {len(df)}")
    
    # Create binary labels
    df = create_binary_labels(df)
    
    return df


if __name__ == "__main__":
    # Test the data loader
    print("Testing data loader...")
    
    # Load a small subset first
    df = load_dataset(limit=1000)
    
    print(f"\nDataset shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    
    if len(df) > 0:
        # Test audio loading
        sample_path = df.iloc[0]['audio_path']
        print(f"\nTesting audio loading: {sample_path}")
        audio = load_audio(sample_path)
        if audio is not None:
            print(f"Audio shape: {audio.shape}, Duration: {len(audio)/22050:.2f}s")
        
        # Test train/val/test split
        if df['label'].sum() > 0:  # Only if we have positive samples
            train_df, val_df, test_df = prepare_dataset(df)
