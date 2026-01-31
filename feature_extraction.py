"""
COVID-19 Cough Classification - Feature Extraction Module
Extracts audio features for deep learning: MFCC, Mel-Spectrogram, Scalogram, etc.
Includes audio enhancement (silence removal, noise reduction).
Supports multiprocessing for faster extraction.
"""

import numpy as np
import librosa
from typing import Dict, Optional, Tuple, List
import torch
import pywt
import noisereduce as nr
from scipy import signal
from multiprocessing import Pool, cpu_count
from pathlib import Path
from tqdm import tqdm
import os


# Default audio parameters
SAMPLE_RATE = 22050
DURATION = 6.0  # seconds
N_MFCC = 40
N_MELS = 128
HOP_LENGTH = 512
N_FFT = 2048


def extract_mfcc(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH
) -> np.ndarray:
    """
    Extract MFCC (Mel-Frequency Cepstral Coefficients) features.
    
    Args:
        y: Audio signal
        sr: Sample rate
        n_mfcc: Number of MFCC coefficients
        n_fft: FFT window size
        hop_length: Hop length for STFT
        
    Returns:
        MFCC matrix of shape (n_mfcc, time_frames)
    """
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length
    )
    
    # Add delta and delta-delta features
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    
    # Stack features: shape (3 * n_mfcc, time_frames)
    features = np.vstack([mfcc, mfcc_delta, mfcc_delta2])
    
    return features


def extract_mel_spectrogram(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH
) -> np.ndarray:
    """
    Extract Mel-spectrogram features.
    
    Args:
        y: Audio signal
        sr: Sample rate
        n_mels: Number of mel bands
        n_fft: FFT window size
        hop_length: Hop length for STFT
        
    Returns:
        Mel-spectrogram in dB scale, shape (n_mels, time_frames)
    """
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    
    # Convert to log scale (dB)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    return mel_spec_db


def extract_zcr(
    y: np.ndarray,
    hop_length: int = HOP_LENGTH
) -> np.ndarray:
    """
    Extract Zero-Crossing Rate.
    
    Args:
        y: Audio signal
        hop_length: Hop length for frame analysis
        
    Returns:
        ZCR array of shape (1, time_frames)
    """
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop_length)
    return zcr


# =============================================================================
# AUDIO ENHANCEMENT (Preprocessing Pipeline)
# =============================================================================

def remove_silence(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    top_db: int = 20
) -> np.ndarray:
    """
    Remove silence from audio signal.
    
    Args:
        y: Audio signal
        sr: Sample rate
        top_db: Threshold below reference to consider as silence
        
    Returns:
        Trimmed audio signal
    """
    # Trim leading and trailing silence
    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    
    # If trimmed to nothing, return original
    if len(y_trimmed) < sr * 0.1:  # Less than 0.1 seconds
        return y
    
    return y_trimmed


def reduce_noise(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    prop_decrease: float = 0.8
) -> np.ndarray:
    """
    Reduce background noise using spectral gating.
    
    Args:
        y: Audio signal
        sr: Sample rate
        prop_decrease: Proportion to reduce noise by
        
    Returns:
        Noise-reduced audio signal
    """
    # Use noisereduce library for spectral gating
    y_reduced = nr.reduce_noise(
        y=y, 
        sr=sr, 
        prop_decrease=prop_decrease,
        stationary=False  # Non-stationary noise reduction
    )
    return y_reduced


def normalize_audio(y: np.ndarray) -> np.ndarray:
    """
    Normalize audio to peak amplitude of 1.0.
    
    Args:
        y: Audio signal
        
    Returns:
        Normalized audio signal
    """
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val
    return y


def enhance_audio(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    remove_silence_flag: bool = True,
    reduce_noise_flag: bool = True,
    normalize_flag: bool = True
) -> np.ndarray:
    """
    Complete audio enhancement pipeline.
    
    Pipeline:
        1. Remove silence (trim)
        2. Reduce background noise
        3. Normalize amplitude
        
    Args:
        y: Audio signal
        sr: Sample rate
        remove_silence_flag: Whether to remove silence
        reduce_noise_flag: Whether to reduce noise
        normalize_flag: Whether to normalize
        
    Returns:
        Enhanced audio signal
    """
    if remove_silence_flag:
        y = remove_silence(y, sr)
    
    if reduce_noise_flag:
        y = reduce_noise(y, sr)
    
    if normalize_flag:
        y = normalize_audio(y)
    
    return y


# =============================================================================
# SCALOGRAM (Continuous Wavelet Transform)
# =============================================================================

def extract_scalogram(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_scales: int = N_MELS,  # Match mel spectrogram dimensions
    wavelet: str = 'morl',  # Morlet wavelet - good for audio
    hop_length: int = HOP_LENGTH
) -> np.ndarray:
    """
    Extract Scalogram using Continuous Wavelet Transform (CWT).
    
    Scalogram provides better time-frequency resolution than STFT-based
    spectrograms, especially for transient events like coughs.
    
    Args:
        y: Audio signal
        sr: Sample rate
        n_scales: Number of scales (similar to n_mels)
        wavelet: Wavelet type ('morl' for Morlet, 'cmor' for complex Morlet)
        hop_length: Hop length for downsampling
        
    Returns:
        Scalogram matrix of shape (n_scales, time_frames)
    """
    # Define scales - logarithmically spaced for frequency-like representation
    # Map to approximate frequency range similar to mel scale
    min_freq = 20  # Hz
    max_freq = sr // 2  # Nyquist frequency
    
    # Convert frequencies to scales (scale ∝ 1/frequency for Morlet)
    frequencies = np.logspace(
        np.log10(min_freq), 
        np.log10(max_freq), 
        n_scales
    )
    
    # For Morlet wavelet: scale = (center_frequency * sr) / frequency
    # Morlet center frequency is approximately 5/(2*pi) ≈ 0.8
    center_freq = pywt.central_frequency(wavelet)
    scales = (center_freq * sr) / frequencies
    scales = scales[::-1]  # Reverse so low frequencies are at bottom
    
    # Compute CWT
    coefficients, _ = pywt.cwt(y, scales, wavelet, sampling_period=1/sr)
    
    # Take magnitude (absolute value)
    scalogram = np.abs(coefficients)
    
    # Downsample to match spectrogram time resolution
    # Target frames = signal_length / hop_length
    target_frames = len(y) // hop_length + 1
    
    if scalogram.shape[1] > target_frames:
        # Downsample using mean pooling
        factor = scalogram.shape[1] // target_frames
        if factor > 1:
            new_length = (scalogram.shape[1] // factor) * factor
            scalogram = scalogram[:, :new_length]
            scalogram = scalogram.reshape(n_scales, -1, factor).mean(axis=2)
    
    # Convert to log scale (similar to dB for spectrogram)
    scalogram = np.log1p(scalogram)
    
    # Normalize to similar range as mel spectrogram
    scalogram = (scalogram - scalogram.mean()) / (scalogram.std() + 1e-8)
    
    return scalogram.astype(np.float32)


def extract_spectral_features(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH
) -> Dict[str, np.ndarray]:
    """
    Extract additional spectral features.
    
    Returns:
        Dictionary with spectral centroid, bandwidth, rolloff, and contrast
    """
    features = {}
    
    # Spectral centroid
    features['spectral_centroid'] = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length
    )
    
    # Spectral bandwidth
    features['spectral_bandwidth'] = librosa.feature.spectral_bandwidth(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length
    )
    
    # Spectral rolloff
    features['spectral_rolloff'] = librosa.feature.spectral_rolloff(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length
    )
    
    # Spectral contrast
    features['spectral_contrast'] = librosa.feature.spectral_contrast(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length
    )
    
    return features


def extract_all_features(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    feature_type: str = 'mel'
) -> np.ndarray:
    """
    Extract features based on the specified type.
    
    Args:
        y: Audio signal
        sr: Sample rate
        feature_type: 'mfcc', 'mel', 'scalogram', or 'combined'
        
    Returns:
        Feature matrix ready for model input
    """
    if feature_type == 'mfcc':
        features = extract_mfcc(y, sr)
        
    elif feature_type == 'mel':
        features = extract_mel_spectrogram(y, sr)
        
    elif feature_type == 'scalogram':
        features = extract_scalogram(y, sr)
        
    elif feature_type == 'combined':
        # Combine multiple feature types
        mfcc = extract_mfcc(y, sr)
        mel = extract_mel_spectrogram(y, sr)
        zcr = extract_zcr(y)
        
        # Align time dimensions (use mel as reference)
        target_frames = mel.shape[1]
        
        # Resize MFCC if needed
        if mfcc.shape[1] != target_frames:
            mfcc = librosa.util.fix_length(mfcc, size=target_frames, axis=1)
        if zcr.shape[1] != target_frames:
            zcr = librosa.util.fix_length(zcr, size=target_frames, axis=1)
            
        features = np.vstack([mel, mfcc, zcr])
        
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")
    
    return features


def normalize_features(features: np.ndarray) -> np.ndarray:
    """
    Normalize features to zero mean and unit variance.
    """
    mean = np.mean(features)
    std = np.std(features)
    if std > 0:
        features = (features - mean) / std
    return features


def pad_or_truncate_features(
    features: np.ndarray,
    target_length: int = 259  # Default for 6s audio at hop_length=512
) -> np.ndarray:
    """
    Pad or truncate feature matrix to fixed length.
    
    Args:
        features: Feature matrix of shape (n_features, time_frames)
        target_length: Target number of time frames
        
    Returns:
        Padded/truncated feature matrix
    """
    current_length = features.shape[1]
    
    if current_length < target_length:
        # Pad with zeros
        padding = target_length - current_length
        features = np.pad(features, ((0, 0), (0, padding)), mode='constant')
    else:
        # Truncate
        features = features[:, :target_length]
        
    return features


def audio_to_tensor(
    audio_path: str,
    sr: int = SAMPLE_RATE,
    duration: float = DURATION,
    feature_type: str = 'mel',
    normalize: bool = True,
    enhance: bool = True  # Audio enhancement enabled by default
) -> Optional[torch.Tensor]:
    """
    Load audio and convert to feature tensor for model input.
    
    Args:
        audio_path: Path to audio file
        sr: Sample rate
        duration: Max duration in seconds
        feature_type: Type of features to extract ('mel', 'mfcc', 'scalogram', 'combined')
        normalize: Whether to normalize features
        enhance: Whether to apply audio enhancement (silence removal, noise reduction)
        
    Returns:
        Feature tensor or None if loading fails
    """
    try:
        # Load audio
        y, _ = librosa.load(audio_path, sr=sr, duration=duration)
        
        # Apply audio enhancement if requested
        if enhance:
            y = enhance_audio(y, sr)
        
        # Pad to fixed duration
        target_samples = int(sr * duration)
        if len(y) < target_samples:
            y = np.pad(y, (0, target_samples - len(y)), mode='constant')
        else:
            y = y[:target_samples]
        
        # Extract features
        features = extract_all_features(y, sr, feature_type)
        
        # Normalize
        if normalize:
            features = normalize_features(features)
        
        # Pad/truncate to fixed length
        features = pad_or_truncate_features(features)
        
        # Convert to tensor and add channel dimension for CNN
        tensor = torch.FloatTensor(features).unsqueeze(0)  # Shape: (1, n_features, time_frames)
        
        return tensor
        
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None


# =============================================================================
# MULTIPROCESSING FEATURE EXTRACTION
# =============================================================================

def _process_single_file(args: tuple) -> Tuple[str, bool]:
    """
    Process a single audio file - designed for multiprocessing.
    
    Args:
        args: Tuple of (audio_path, output_dir, feature_type, enhance, reduce_noise_flag)
        
    Returns:
        Tuple of (file_id, success_status)
    """
    audio_path, output_dir, feature_type, enhance, reduce_noise_flag = args
    
    try:
        # Load audio
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=DURATION)
        
        # Apply enhancement
        if enhance:
            y = enhance_audio(
                y, sr,
                remove_silence_flag=True,
                reduce_noise_flag=reduce_noise_flag,
                normalize_flag=True
            )
        
        # Pad to fixed duration
        target_samples = int(SAMPLE_RATE * DURATION)
        if len(y) < target_samples:
            y = np.pad(y, (0, target_samples - len(y)), mode='constant')
        else:
            y = y[:target_samples]
        
        # Extract features
        features = extract_all_features(y, SAMPLE_RATE, feature_type)
        features = normalize_features(features)
        features = pad_or_truncate_features(features)
        
        # Save to cache
        file_id = Path(audio_path).stem
        cache_path = Path(output_dir) / f"{file_id}.npy"
        np.save(cache_path, features.astype(np.float32))
        
        return file_id, True
        
    except Exception as e:
        return Path(audio_path).stem, False


def extract_features_parallel(
    audio_files: List[str],
    output_dir: str,
    feature_type: str = 'mel',
    enhance: bool = True,
    reduce_noise: bool = False,  # Disabled by default - very slow
    n_workers: int = None,
    skip_existing: bool = True
) -> Tuple[int, int]:
    """
    Extract features from multiple audio files using multiprocessing.
    
    Args:
        audio_files: List of audio file paths
        output_dir: Directory to save cached features (.npy files)
        feature_type: Type of features ('mel', 'mfcc', 'scalogram', 'combined')
        enhance: Whether to apply audio enhancement
        reduce_noise: Whether to apply noise reduction (slow!)
        n_workers: Number of parallel workers (default: CPU count - 1)
        skip_existing: Skip files that are already processed
        
    Returns:
        Tuple of (success_count, failed_count)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Skip already processed files
    if skip_existing:
        existing = set(p.stem for p in Path(output_dir).glob("*.npy"))
        original_count = len(audio_files)
        audio_files = [f for f in audio_files if Path(f).stem not in existing]
        skipped = original_count - len(audio_files)
        if skipped > 0:
            print(f"Skipping {skipped} already processed files")
    
    if not audio_files:
        print("All files already processed!")
        return 0, 0
    
    # Determine number of workers
    n_workers = n_workers or max(1, cpu_count() - 1)
    print(f"Processing {len(audio_files)} files with {n_workers} workers...")
    
    # Prepare arguments for each file
    args = [(f, output_dir, feature_type, enhance, reduce_noise) for f in audio_files]
    
    # Process with multiprocessing
    success = 0
    failed = 0
    
    with Pool(n_workers) as pool:
        results = list(tqdm(
            pool.imap(_process_single_file, args),
            total=len(args),
            desc="Extracting features"
        ))
    
    for file_id, status in results:
        if status:
            success += 1
        else:
            failed += 1
    
    print(f"\nCompleted: {success} successful, {failed} failed")
    return success, failed


def get_audio_files(data_dir: str) -> List[str]:
    """
    Get all audio files from a directory.
    
    Args:
        data_dir: Directory containing audio files
        
    Returns:
        List of audio file paths
    """
    audio_extensions = ['.webm', '.ogg', '.wav', '.mp3', '.flac']
    audio_files = []
    
    data_path = Path(data_dir)
    for ext in audio_extensions:
        audio_files.extend(data_path.glob(f"*{ext}"))
    
    return [str(f) for f in audio_files]


if __name__ == "__main__":
    import time
    
    print("=" * 60)
    print("COVID-19 COUGH FEATURE EXTRACTION")
    print("=" * 60)
    
    # Configuration
    data_dir = "coughvid_20211012"
    cache_dir = "cached_features/mel"
    feature_type = "mel"
    
    # Get audio files
    audio_files = get_audio_files(data_dir)
    print(f"\nFound {len(audio_files)} audio files")
    
    if not audio_files:
        print("No audio files found! Running test with synthetic signal...")
        # Test with synthetic signal
        sr = SAMPLE_RATE
        duration = 3.0
        t = np.linspace(0, duration, int(sr * duration))
        y = np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.randn(len(t))
        
        print(f"Test signal: {len(y)} samples, {duration}s at {sr}Hz")
        mfcc = extract_mfcc(y, sr)
        print(f"MFCC shape: {mfcc.shape}")
        mel = extract_mel_spectrogram(y, sr)
        print(f"Mel-spectrogram shape: {mel.shape}")
        print("\nFeature extraction test completed!")
    else:
        # Run parallel extraction
        start_time = time.time()
        
        success, failed = extract_features_parallel(
            audio_files=audio_files,
            output_dir=cache_dir,
            feature_type=feature_type,
            enhance=True,
            reduce_noise=False,  # Disabled for speed
            n_workers=None  # Auto-detect
        )
        
        elapsed = time.time() - start_time
        
        print(f"\n{'=' * 60}")
        print(f"Total time: {elapsed:.1f}s")
        if len(audio_files) > 0:
            print(f"Speed: {len(audio_files) / elapsed:.1f} files/second")
        print(f"Cache directory: {cache_dir}")
        print("=" * 60)