#!/usr/bin/env python
"""
Run experiments with different feature sets.
Extracts features (if needed) and trains models for each feature set.

Usage:
    python run_experiments.py                    # Run all feature sets
    python run_experiments.py --sets baseline delta  # Run specific sets
    python run_experiments.py --extract_only     # Only extract, don't train
"""

import subprocess
import sys
from pathlib import Path
import argparse

FEATURE_SETS = ['baseline', 'flatness', 'contrast', 'full', 'delta']

def run_command(cmd: list, description: str):
    """Run a command and print output."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print('='*60)
    
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode == 0

def check_cache_exists(feature_set: str) -> tuple:
    """Check if cache directories exist for a feature set."""
    coswara_cache = Path(f"cached_features/coswara_{feature_set}/_index.npz")
    virufy_cache = Path(f"cached_features/virufy_{feature_set}/_index.npz")
    return coswara_cache.exists(), virufy_cache.exists()

def main():
    parser = argparse.ArgumentParser(description='Run feature extraction and training experiments')
    parser.add_argument('--sets', nargs='+', default=FEATURE_SETS,
                        choices=FEATURE_SETS, help='Feature sets to test')
    parser.add_argument('--extract_only', action='store_true', help='Only extract features')
    parser.add_argument('--train_only', action='store_true', help='Only train (skip extraction)')
    parser.add_argument('--workers', type=int, default=8, help='Number of parallel workers')
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs')
    parser.add_argument('--force_extract', action='store_true', help='Re-extract even if cache exists')
    
    args = parser.parse_args()
    
    results = {}
    
    for feature_set in args.sets:
        print(f"\n{'#'*60}")
        print(f"# FEATURE SET: {feature_set.upper()}")
        print(f"{'#'*60}")
        
        coswara_exists, virufy_exists = check_cache_exists(feature_set)
        
        # Extract features if needed
        if not args.train_only:
            # Coswara
            if not coswara_exists or args.force_extract:
                run_command(
                    [sys.executable, 'preprocess.py', 
                     '--feature_set', feature_set, 
                     '--workers', str(args.workers)],
                    f"Extract Coswara features ({feature_set})"
                )
            else:
                print(f"Coswara cache exists for {feature_set}, skipping extraction")
            
            # Virufy
            if not virufy_exists or args.force_extract:
                run_command(
                    [sys.executable, 'preprocess_virufy.py', 
                     '--feature_set', feature_set, 
                     '--workers', str(args.workers)],
                    f"Extract Virufy features ({feature_set})"
                )
            else:
                print(f"Virufy cache exists for {feature_set}, skipping extraction")
        
        # Train models
        if not args.extract_only:
            run_command(
                [sys.executable, 'train.py', 
                 '--feature_set', feature_set,
                 '--compare_all', 
                 '--epochs', str(args.epochs)],
                f"Train all models ({feature_set})"
            )
    
    print(f"\n{'='*60}")
    print("ALL EXPERIMENTS COMPLETE")
    print(f"{'='*60}")
    print(f"Tested feature sets: {args.sets}")
    print("\nCache directories created:")
    for fs in args.sets:
        print(f"  - cached_features/coswara_{fs}/")
        print(f"  - cached_features/virufy_{fs}/")


if __name__ == "__main__":
    main()
