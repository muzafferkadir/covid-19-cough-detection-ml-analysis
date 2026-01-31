"""
COVID-19 Cough Classification - Feature Pre-processing Script
Extract all features once and save to disk for faster training.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import argparse
import warnings

warnings.filterwarnings('ignore')

from data_loader import load_dataset, prepare_dataset, DATASET_PATH
from feature_extraction import audio_to_tensor, SAMPLE_RATE, DURATION

# Output directory for cached features
CACHE_DIR = Path("cached_features")


def process_single_file(args):
    """Process a single audio file and save features."""
    idx, row, feature_type, cache_dir, enhance = args
    
    audio_path = row['audio_path']
    uuid = row['uuid']
    label = row['label']
    
    output_path = cache_dir / f"{uuid}.npz"
    
    # Skip if already processed
    if output_path.exists():
        return idx, True, "cached"
    
    try:
        # Extract features with optional audio enhancement
        tensor = audio_to_tensor(
            audio_path,
            sr=SAMPLE_RATE,
            duration=DURATION,
            feature_type=feature_type,
            enhance=enhance
        )
        
        if tensor is None:
            return idx, False, "failed to load"
        
        # Save to disk
        np.savez_compressed(
            output_path,
            features=tensor.numpy(),
            label=label
        )
        
        return idx, True, "success"
        
    except Exception as e:
        return idx, False, str(e)


def preprocess_dataset(
    feature_type: str = 'mel',
    limit: int = None,
    num_workers: int = None,  # Auto-detect CPU count
    enhance: bool = True  # Audio enhancement enabled by default
):
    """
    Extract and cache all features to disk.
    
    Args:
        feature_type: Type of features ('mel', 'mfcc', 'scalogram', 'combined')
        limit: Optional limit on samples
        num_workers: Number of parallel workers (default: CPU count - 1)
        enhance: Whether to apply audio enhancement (silence removal, noise reduction)
    """
    from multiprocessing import cpu_count
    
    # Auto-detect workers if not specified
    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)
    
    # Create cache directory
    cache_dir = CACHE_DIR / feature_type
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("  FEATURE PRE-PROCESSING")
    print("="*60)
    print(f"\nFeature type: {feature_type}")
    print(f"Audio enhancement: {enhance}")
    print(f"Cache directory: {cache_dir}")
    print(f"Workers: {num_workers}")
    
    # Load dataset
    print("\nLoading dataset...")
    df = load_dataset(limit=limit)
    
    # Create labels if needed
    if df['label'].sum() < 10:
        print("Creating synthetic labels for demonstration...")
        df['label'] = np.random.binomial(1, 0.3, len(df))
    
    print(f"Total samples: {len(df)}")
    
    # Prepare arguments for parallel processing
    args_list = [
        (idx, row, feature_type, cache_dir, enhance)
        for idx, row in df.iterrows()
    ]
    
    # Process files with progress bar
    print("\nExtracting features...")
    success_count = 0
    fail_count = 0
    cached_count = 0
    
    # Use multiprocessing for faster extraction
    if num_workers > 1:
        from multiprocessing import Pool
        with Pool(num_workers) as pool:
            results = list(tqdm(
                pool.imap(process_single_file, args_list),
                total=len(args_list),
                desc="Processing"
            ))
        
        for idx, success, msg in results:
            if success:
                if msg == "cached":
                    cached_count += 1
                else:
                    success_count += 1
            else:
                fail_count += 1
    else:
        # Single process fallback
        for args in tqdm(args_list, desc="Processing"):
            idx, success, msg = process_single_file(args)
            if success:
                if msg == "cached":
                    cached_count += 1
                else:
                    success_count += 1
            else:
                fail_count += 1
    
    print("\n" + "="*60)
    print("  PRE-PROCESSING COMPLETE")
    print("="*60)
    print(f"\nSuccessfully processed: {success_count}")
    print(f"Already cached: {cached_count}")
    print(f"Failed: {fail_count}")
    print(f"\nCached features saved to: {cache_dir}")
    
    # Save metadata
    metadata_path = cache_dir / "metadata.csv"
    df[['uuid', 'label', 'audio_path']].to_csv(metadata_path, index=False)
    print(f"Metadata saved to: {metadata_path}")
    
    return cache_dir


def verify_cache(feature_type: str = 'mel'):
    """Verify cached features are loadable."""
    cache_dir = CACHE_DIR / feature_type
    
    if not cache_dir.exists():
        print(f"Cache directory not found: {cache_dir}")
        return False
    
    files = list(cache_dir.glob("*.npz"))
    print(f"\nVerifying {len(files)} cached files...")
    
    # Test loading a few files
    for i, f in enumerate(files[:5]):
        try:
            data = np.load(f)
            features = data['features']
            label = data['label']
            print(f"  {f.name}: shape={features.shape}, label={label}")
        except Exception as e:
            print(f"  Error loading {f.name}: {e}")
            return False
    
    print("\n✓ Cache verification passed!")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Pre-process audio features')
    parser.add_argument('--feature', type=str, default='mel',
                        choices=['mel', 'mfcc', 'scalogram', 'combined'],
                        help='Feature type to extract')
    parser.add_argument('--no-enhance', action='store_true',
                        help='Disable audio enhancement (silence removal, noise reduction)')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of samples')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of parallel workers')
    parser.add_argument('--verify', action='store_true',
                        help='Only verify existing cache')
    
    args = parser.parse_args()
    
    if args.verify:
        verify_cache(args.feature)
    else:
        preprocess_dataset(
            feature_type=args.feature,
            limit=args.limit,
            num_workers=args.workers,
            enhance=not args.no_enhance  # Default True, --no-enhance sets to False
        )
        verify_cache(args.feature)
