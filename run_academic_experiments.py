"""
Academic Paper Experiments - COVID-19 Cough Classification
=========================================================

This script runs all experiments for the academic paper:
- Compares Wider MLP vs CNN1D architectures
- Tests multiple feature sets (baseline, delta, flatness, full)
- Ablation study: Audio preprocessing ON vs OFF
- Cross-dataset generalization: Coswara -> Virufy

Paper Structure:
1. Table 1: Effect of Feature Engineering (4 feature sets × 2 models × 2 datasets)
2. Table 2: Effect of Audio Preprocessing (Preprocessed vs Raw × 2 models × 2 datasets)
3. Table 3: Cross-Dataset Generalization Summary

Usage:
    python run_academic_experiments.py --phase all     # Run everything
    python run_academic_experiments.py --phase extract  # Only feature extraction
    python run_academic_experiments.py --phase train    # Only training
    python run_academic_experiments.py --feature_set delta --models wider_mlp cnn1d
"""

import subprocess
import sys
from pathlib import Path
import json
from datetime import datetime

# Configuration
FEATURE_SETS = ['baseline', 'delta', 'flatness', 'full']  # All feature sets to test
MODELS = ['wider_mlp', 'cnn1d']  # Main models for paper
PREPROCESSING = [True, False]  # With and without preprocessing
WORKERS = 8
EPOCHS = 50

def run_command(cmd, description=""):
    """Run a command and capture output."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print('='*60)
    
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode == 0


def extract_features():
    """Phase 1: Extract all feature sets with and without preprocessing."""
    print("\n" + "="*80)
    print("PHASE 1: FEATURE EXTRACTION")
    print("="*80)
    
    for feature_set in FEATURE_SETS:
        for use_preprocess in PREPROCESSING:
            preprocess_flag = "" if use_preprocess else "--no_preprocess"
            preprocess_label = "preprocessed" if use_preprocess else "raw"
            
            # Check if already done
            cache_suffix = feature_set if use_preprocess else f"{feature_set}_raw"
            coswara_cache = Path(f"cached_features/coswara_{cache_suffix}")
            virufy_cache = Path(f"cached_features/virufy_{cache_suffix}")
            
            if coswara_cache.exists() and virufy_cache.exists():
                print(f"\n[SKIP] {feature_set} ({preprocess_label}) - already extracted")
                continue
            
            # Extract Coswara
            if not coswara_cache.exists():
                cmd = ["python", "preprocess.py", 
                       "--feature_set", feature_set, 
                       "--workers", str(WORKERS)]
                if not use_preprocess:
                    cmd.append("--no_preprocess")
                
                run_command(cmd, f"Coswara - {feature_set} ({preprocess_label})")
            
            # Extract Virufy
            if not virufy_cache.exists():
                cmd = ["python", "preprocess_virufy.py", 
                       "--feature_set", feature_set, 
                       "--workers", str(WORKERS)]
                if not use_preprocess:
                    cmd.append("--no_preprocess")
                
                run_command(cmd, f"Virufy - {feature_set} ({preprocess_label})")


def train_models():
    """Phase 2: Train all model configurations."""
    print("\n" + "="*80)
    print("PHASE 2: MODEL TRAINING")
    print("="*80)
    
    results = {}
    
    for feature_set in FEATURE_SETS:
        for use_preprocess in PREPROCESSING:
            # Feature set name for train.py
            cache_suffix = feature_set if use_preprocess else f"{feature_set}_raw"
            preprocess_label = "preprocessed" if use_preprocess else "raw"
            
            # Check if cache exists
            coswara_cache = Path(f"cached_features/coswara_{cache_suffix}")
            if not coswara_cache.exists():
                print(f"\n[SKIP] {cache_suffix} - features not extracted")
                continue
            
            for model in MODELS:
                print(f"\n" + "-"*60)
                print(f"Training: {model.upper()} with {feature_set} ({preprocess_label})")
                print("-"*60)
                
                cmd = ["python", "train.py",
                       "--feature_set", cache_suffix,
                       "--model", model,
                       "--epochs", str(EPOCHS)]
                
                run_command(cmd, f"{model} - {feature_set} ({preprocess_label})")


def generate_tables():
    """Phase 3: Generate summary tables for the paper."""
    print("\n" + "="*80)
    print("PHASE 3: GENERATING PAPER TABLES")
    print("="*80)
    
    print("""
    
    ┌────────────────────────────────────────────────────────────────────────┐
    │                     TABLE 1: FEATURE SET COMPARISON                    │
    ├──────────────┬─────────────────────────┬─────────────────────────────┤
    │ Feature Set  │      Wider MLP          │         CNN1D               │
    │              │ Coswara   Virufy (Ext)  │ Coswara    Virufy (Ext)     │
    ├──────────────┼─────────────────────────┼─────────────────────────────┤
    │ Baseline(25) │   ---        ---        │   ---         ---           │
    │ Delta (45)   │   ---        ---        │   ---         ---           │
    │ Flatness(26) │   ---        ---        │   ---         ---           │
    │ Full (33)    │   ---        ---        │   ---         ---           │
    └──────────────┴─────────────────────────┴─────────────────────────────┘
    
    
    ┌────────────────────────────────────────────────────────────────────────┐
    │              TABLE 2: AUDIO PREPROCESSING ABLATION                     │
    ├──────────────┬─────────────────────────┬─────────────────────────────┤
    │              │      Wider MLP          │         CNN1D               │
    │ Preprocessing│ Coswara   Virufy (Ext)  │ Coswara    Virufy (Ext)     │
    ├──────────────┼─────────────────────────┼─────────────────────────────┤
    │ Preprocessed │   ---        ---        │   ---         ---           │
    │ Raw Audio    │   ---        ---        │   ---         ---           │
    └──────────────┴─────────────────────────┴─────────────────────────────┘
    
    
    Fill these tables with the actual AUC values from training logs.
    Virufy results show cross-dataset generalization performance.
    """)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Run academic paper experiments')
    parser.add_argument('--phase', type=str, default='all',
                        choices=['all', 'extract', 'train', 'tables'],
                        help='Which phase to run')
    parser.add_argument('--feature_sets', type=str, nargs='+', 
                        default=['baseline', 'delta', 'flatness', 'full'],
                        help='Feature sets to test')
    parser.add_argument('--models', type=str, nargs='+',
                        default=['wider_mlp', 'cnn1d'],
                        help='Models to train')
    parser.add_argument('--workers', type=int, default=8,
                        help='Number of workers for feature extraction')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Training epochs')
    
    args = parser.parse_args()
    
    global FEATURE_SETS, MODELS, WORKERS, EPOCHS
    FEATURE_SETS = args.feature_sets
    MODELS = args.models
    WORKERS = args.workers
    EPOCHS = args.epochs
    
    print("\n" + "="*80)
    print("COVID-19 COUGH CLASSIFICATION - ACADEMIC PAPER EXPERIMENTS")
    print("="*80)
    print(f"Feature Sets: {FEATURE_SETS}")
    print(f"Models: {MODELS}")
    print(f"Preprocessing: ON and OFF")
    print(f"Workers: {WORKERS}")
    print(f"Epochs: {EPOCHS}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    if args.phase in ['all', 'extract']:
        extract_features()
    
    if args.phase in ['all', 'train']:
        train_models()
    
    if args.phase in ['all', 'tables']:
        generate_tables()
    
    print("\n" + "="*80)
    print("EXPERIMENTS COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
