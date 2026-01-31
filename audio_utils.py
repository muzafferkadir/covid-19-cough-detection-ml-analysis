"""
Audio Preprocessing Pipeline for COVID-19 Cough Detection
Normalizes and cleans audio files for better cross-dataset performance.

Features:
- Silence trimming
- Bandpass filter (remove rumble and hiss)
- Spectral noise reduction
- Volume normalization
- Resampling to standard sample rate

Usage:
    from audio_utils import AudioPreprocessor
    
    preprocessor = AudioPreprocessor()
    y_clean = preprocessor.process(y, sr)
"""

import numpy as np
import librosa
from scipy import signal
from scipy.ndimage import uniform_filter1d
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')


class AudioPreprocessor:
    """Audio preprocessing pipeline for cough detection."""
    
    def __init__(
        self,
        target_sr: int = 22050,
        target_duration: float = 5.0,
        trim_silence: bool = True,
        normalize: bool = True,
        reduce_noise: bool = True,
        highpass_freq: int = 100,
        lowpass_freq: int = 8000
    ):
        """
        Initialize the audio preprocessor.
        
        Args:
            target_sr: Target sample rate
            target_duration: Target duration in seconds
            trim_silence: Whether to trim leading/trailing silence
            normalize: Whether to normalize volume
            reduce_noise: Whether to apply noise reduction
            highpass_freq: High-pass filter cutoff (Hz) - removes rumble
            lowpass_freq: Low-pass filter cutoff (Hz) - removes hiss
        """
        self.target_sr = target_sr
        self.target_duration = target_duration
        self.trim_silence = trim_silence
        self.normalize = normalize
        self.reduce_noise = reduce_noise
        self.highpass_freq = highpass_freq
        self.lowpass_freq = lowpass_freq
    
    def process(self, y: np.ndarray, sr: int) -> np.ndarray:
        """
        Apply full preprocessing pipeline to audio.
        
        Args:
            y: Audio signal
            sr: Sample rate
            
        Returns:
            Processed audio signal at target sample rate
        """
        # Resample if needed
        if sr != self.target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.target_sr)
            sr = self.target_sr
        
        # Convert to mono if stereo
        if len(y.shape) > 1:
            y = librosa.to_mono(y)
        
        # Trim silence
        if self.trim_silence:
            try:
                y = self._trim_silence(y, sr)
            except Exception:
                pass
        
        # Apply bandpass filter
        try:
            y = self._bandpass_filter(y, sr)
        except Exception:
            pass
        
        # Reduce noise
        if self.reduce_noise:
            try:
                y = self._reduce_noise(y, sr)
            except Exception:
                pass
        
        # Normalize volume
        if self.normalize:
            try:
                y = self._normalize(y)
            except Exception:
                pass
        
        # Pad or truncate to target duration
        y = self._fix_length(y, sr)
        
        return y
    
    def _trim_silence(self, y: np.ndarray, sr: int, 
                      top_db: int = 25, frame_length: int = 2048) -> np.ndarray:
        """Trim leading and trailing silence."""
        try:
            y_trimmed, _ = librosa.effects.trim(
                y, 
                top_db=top_db,
                frame_length=frame_length
            )
            # Only use trimmed if it's not too short
            if len(y_trimmed) > sr * 0.3:  # At least 0.3 seconds
                return y_trimmed
        except Exception:
            pass
        return y
    
    def _bandpass_filter(self, y: np.ndarray, sr: int) -> np.ndarray:
        """Apply bandpass filter to remove low rumble and high hiss."""
        try:
            # Normalize frequencies to Nyquist
            nyquist = sr / 2
            low = self.highpass_freq / nyquist
            high = min(self.lowpass_freq / nyquist, 0.99)  # Must be < 1
            
            if low >= high:
                return y
            
            # Design Butterworth bandpass filter
            b, a = signal.butter(4, [low, high], btype='band')
            
            # Apply filter
            y_filtered = signal.filtfilt(b, a, y)
            
            return y_filtered.astype(np.float32)
        except Exception:
            return y
    
    def _reduce_noise(self, y: np.ndarray, sr: int) -> np.ndarray:
        """
        Simple spectral noise reduction using spectral gating.
        Estimates noise from quietest parts and subtracts it.
        """
        try:
            # Compute STFT
            n_fft = 2048
            hop_length = 512
            
            D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
            magnitude = np.abs(D)
            phase = np.angle(D)
            
            # Estimate noise floor from quietest 10% of frames
            frame_energy = np.sum(magnitude ** 2, axis=0)
            noise_frames = frame_energy < np.percentile(frame_energy, 10)
            
            if np.sum(noise_frames) > 0:
                noise_profile = np.mean(magnitude[:, noise_frames], axis=1, keepdims=True)
            else:
                noise_profile = np.min(magnitude, axis=1, keepdims=True)
            
            # Spectral subtraction with over-subtraction factor
            alpha = 2.0  # Over-subtraction factor
            beta = 0.01  # Spectral floor
            
            magnitude_clean = magnitude - alpha * noise_profile
            magnitude_clean = np.maximum(magnitude_clean, beta * magnitude)
            
            # Smooth the magnitude
            magnitude_clean = uniform_filter1d(magnitude_clean, size=3, axis=1)
            
            # Reconstruct signal
            D_clean = magnitude_clean * np.exp(1j * phase)
            y_clean = librosa.istft(D_clean, hop_length=hop_length)
            
            return y_clean.astype(np.float32)
        except Exception:
            return y
    
    def _normalize(self, y: np.ndarray, target_db: float = -20.0) -> np.ndarray:
        """Normalize audio to target dB level (peak normalization)."""
        try:
            # Calculate current peak
            peak = np.max(np.abs(y))
            
            if peak > 0:
                # Peak normalize first
                y = y / peak
                
                # Then scale to target RMS
                current_rms = np.sqrt(np.mean(y ** 2))
                target_rms = 10 ** (target_db / 20)
                
                if current_rms > 0:
                    y = y * (target_rms / current_rms)
                
                # Clip to prevent clipping
                y = np.clip(y, -1.0, 1.0)
            
            return y.astype(np.float32)
        except Exception:
            return y
    
    def _fix_length(self, y: np.ndarray, sr: int) -> np.ndarray:
        """Pad or truncate to target duration."""
        target_length = int(self.target_duration * sr)
        
        if len(y) > target_length:
            # Truncate from center
            start = (len(y) - target_length) // 2
            y = y[start:start + target_length]
        elif len(y) < target_length:
            # Pad with zeros
            pad_length = target_length - len(y)
            pad_left = pad_length // 2
            pad_right = pad_length - pad_left
            y = np.pad(y, (pad_left, pad_right), mode='constant')
        
        return y


def preprocess_audio_file(
    audio_path: str,
    target_sr: int = 22050,
    target_duration: float = 5.0,
    **kwargs
) -> Tuple[np.ndarray, int]:
    """
    Load and preprocess an audio file.
    
    Args:
        audio_path: Path to audio file
        target_sr: Target sample rate
        target_duration: Target duration in seconds
        **kwargs: Additional arguments for AudioPreprocessor
        
    Returns:
        Tuple of (processed_audio, sample_rate)
    """
    # Load audio
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    
    # Process
    preprocessor = AudioPreprocessor(
        target_sr=target_sr,
        target_duration=target_duration,
        **kwargs
    )
    
    y_processed = preprocessor.process(y, sr)
    
    return y_processed, target_sr


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        audio_path = sys.argv[1]
        y_raw, sr = librosa.load(audio_path, sr=22050)
        
        preprocessor = AudioPreprocessor()
        y_clean = preprocessor.process(y_raw, sr)
        
        print(f"Audio: {audio_path}")
        print(f"{'Metric':<20} {'Raw':>12} {'Processed':>12}")
        print("-" * 46)
        print(f"{'Duration (s)':<20} {len(y_raw)/sr:>12.2f} {len(y_clean)/sr:>12.2f}")
        print(f"{'RMS Energy':<20} {np.sqrt(np.mean(y_raw**2)):>12.4f} {np.sqrt(np.mean(y_clean**2)):>12.4f}")
        print(f"{'Peak Amplitude':<20} {np.max(np.abs(y_raw)):>12.4f} {np.max(np.abs(y_clean)):>12.4f}")
    else:
        print("Usage: python audio_utils.py <audio_file>")
        print("\nAudioPreprocessor features:")
        print("  - Silence trimming")
        print("  - Bandpass filtering (100-8000 Hz)")
        print("  - Spectral noise reduction")
        print("  - Volume normalization")
        print("  - Duration standardization")
