"""
Complete Ablation Study Runner
Runs ALL combinations of models, features, and preprocessing for academic paper.

Total Experiments:
- MFCC-based: 3 models × 4 features × 2 preprocessing = 24
- Mel-spectrogram: 3 models × 2 preprocessing = 6
- TOTAL: 30 experiments

Models:
- MFCC: wider_mlp, cnn1d, lstm
- Mel: resnet18, resnet34, resnet50

Usage:
    python run_all_ablation.py                    # Run all experiments
    python run_all_ablation.py --epochs 30        # Faster with 30 epochs
    python run_all_ablation.py --skip_preprocess  # Skip feature extraction
"""

import subprocess
import json
import re
import sys
import os
from datetime import datetime
from pathlib import Path
import argparse

# Configuration - Use venv Python if available
VENV_PYTHON = Path("venv/Scripts/python.exe")
if VENV_PYTHON.exists():
    PYTHON = str(VENV_PYTHON.absolute())
else:
    PYTHON = sys.executable
EPOCHS = 50

# MFCC-based experiments (train.py)
MFCC_MODELS = ['wider_mlp', 'cnn1d', 'lstm']
MFCC_FEATURES = ['baseline', 'delta', 'flatness', 'full']
PREPROCESSING = ['preprocessed', 'raw']

# Mel-spectrogram experiments (train_mel.py)
MEL_MODELS = ['resnet18', 'resnet34', 'resnet50']


def run_command(cmd, description):
    """Run a command and return output."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print('='*60)
    
    try:
        result = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True, 
            timeout=1800  # 30 min timeout
        )
        return result.stdout + result.stderr, result.returncode
    except subprocess.TimeoutExpired:
        return "TIMEOUT", -1
    except Exception as e:
        return str(e), -1


def parse_mfcc_results(output):
    """Parse train.py output to extract metrics."""
    results = {
        'coswara_auc': None, 'coswara_f1': None, 'coswara_acc': None,
        'coswara_precision': None, 'coswara_recall': None,
        'virufy_auc': None, 'virufy_f1': None, 'virufy_acc': None,
        'virufy_precision': None, 'virufy_recall': None,
    }
    
    # Parse Test Results (Coswara)
    test_section = re.search(r'Final Test Evaluation.*?Confusion Matrix:', output, re.DOTALL)
    if test_section:
        section = test_section.group(0)
        for metric, pattern in [
            ('coswara_acc', r'Accuracy:\s+(\d+\.\d+)'),
            ('coswara_precision', r'Precision:\s+(\d+\.\d+)'),
            ('coswara_recall', r'Recall:\s+(\d+\.\d+)'),
            ('coswara_f1', r'F1 Score:\s+(\d+\.\d+)'),
            ('coswara_auc', r'ROC-AUC:\s+(\d+\.\d+)'),
        ]:
            match = re.search(pattern, section)
            if match:
                results[metric] = float(match.group(1))
    
    # Parse Virufy Results
    virufy_section = re.search(r'External Test Evaluation.*?Confusion Matrix \(Virufy\):', output, re.DOTALL)
    if virufy_section:
        section = virufy_section.group(0)
        for metric, pattern in [
            ('virufy_acc', r'Accuracy:\s+(\d+\.\d+)'),
            ('virufy_precision', r'Precision:\s+(\d+\.\d+)'),
            ('virufy_recall', r'Recall:\s+(\d+\.\d+)'),
            ('virufy_f1', r'F1 Score:\s+(\d+\.\d+)'),
            ('virufy_auc', r'ROC-AUC:\s+(\d+\.\d+)'),
        ]:
            match = re.search(pattern, section)
            if match:
                results[metric] = float(match.group(1))
    
    return results


def parse_mel_results(output):
    """Parse train_mel.py output to extract metrics."""
    results = {
        'coswara_auc': None, 'coswara_f1': None, 'coswara_acc': None,
        'coswara_precision': None, 'coswara_recall': None,
        'virufy_auc': None, 'virufy_f1': None, 'virufy_acc': None,
        'virufy_precision': None, 'virufy_recall': None,
    }
    
    # Parse Test Results (Coswara)
    test_section = re.search(r'Test Evaluation \(Coswara\).*?Confusion Matrix:', output, re.DOTALL)
    if test_section:
        section = test_section.group(0)
        for metric, pattern in [
            ('coswara_acc', r'Accuracy:\s+(\d+\.\d+)'),
            ('coswara_precision', r'Precision:\s+(\d+\.\d+)'),
            ('coswara_recall', r'Recall:\s+(\d+\.\d+)'),
            ('coswara_f1', r'F1 Score:\s+(\d+\.\d+)'),
            ('coswara_auc', r'ROC-AUC:\s+(\d+\.\d+)'),
        ]:
            match = re.search(pattern, section)
            if match:
                results[metric] = float(match.group(1))
    
    # Parse Virufy Results
    virufy_section = re.search(r'External Test:.*?Confusion Matrix \(Virufy', output, re.DOTALL)
    if virufy_section:
        section = virufy_section.group(0)
        for metric, pattern in [
            ('virufy_acc', r'Accuracy:\s+(\d+\.\d+)'),
            ('virufy_precision', r'Precision:\s+(\d+\.\d+)'),
            ('virufy_recall', r'Recall:\s+(\d+\.\d+)'),
            ('virufy_f1', r'F1 Score:\s+(\d+\.\d+)'),
            ('virufy_auc', r'ROC-AUC:\s+(\d+\.\d+)'),
        ]:
            match = re.search(pattern, section)
            if match:
                results[metric] = float(match.group(1))
    
    return results


def ensure_features_extracted(workers=8):
    """Ensure all feature caches exist."""
    print("\n" + "="*60)
    print("PHASE 1: Feature Extraction")
    print("="*60)
    
    # MFCC features
    for feature in MFCC_FEATURES:
        for preprocess in PREPROCESSING:
            # Coswara
            if preprocess == 'raw':
                cache_dir = Path(f"cached_features/coswara_{feature}_raw")
            else:
                cache_dir = Path(f"cached_features/coswara_{feature}")
            
            if not (cache_dir / '_index.npz').exists():
                cmd = [PYTHON, 'preprocess.py', '--feature_set', feature, '--workers', str(workers)]
                if preprocess == 'raw':
                    cmd.append('--no_preprocess')
                run_command(cmd, f"Extract Coswara {feature} ({preprocess})")
            
            # Virufy
            if preprocess == 'raw':
                cache_dir = Path(f"cached_features/virufy_{feature}_raw")
            else:
                cache_dir = Path(f"cached_features/virufy_{feature}")
            
            if not (cache_dir / '_index.npz').exists():
                cmd = [PYTHON, 'preprocess_virufy.py', '--feature_set', feature, '--workers', str(workers)]
                if preprocess == 'raw':
                    cmd.append('--no_preprocess')
                run_command(cmd, f"Extract Virufy {feature} ({preprocess})")
    
    # Mel spectrograms
    for preprocess in PREPROCESSING:
        if preprocess == 'raw':
            coswara_cache = Path("cached_features/coswara_mel")
            virufy_cache = Path("cached_features/virufy_mel")
            clean_flag = False
        else:
            coswara_cache = Path("cached_features/coswara_mel_clean")
            virufy_cache = Path("cached_features/virufy_mel_clean")
            clean_flag = True
        
        if not (coswara_cache / '_index.npz').exists() or not (virufy_cache / '_index.npz').exists():
            cmd = [PYTHON, 'preprocess_mel.py', '--dataset', 'both', '--workers', str(workers)]
            if clean_flag:
                cmd.append('--clean')
            run_command(cmd, f"Extract Mel spectrograms ({preprocess})")


def run_mfcc_experiments(epochs, results_list):
    """Run all MFCC-based experiments."""
    print("\n" + "="*60)
    print("PHASE 2: MFCC-based Experiments")
    print(f"Total: {len(MFCC_MODELS) * len(MFCC_FEATURES) * len(PREPROCESSING)} experiments")
    print("="*60)
    
    total = len(MFCC_MODELS) * len(MFCC_FEATURES) * len(PREPROCESSING)
    current = 0
    
    for model in MFCC_MODELS:
        for feature in MFCC_FEATURES:
            for preprocess in PREPROCESSING:
                current += 1
                
                # Build feature argument
                if preprocess == 'raw':
                    feature_arg = f"{feature}_raw"
                else:
                    feature_arg = feature
                
                cmd = [
                    PYTHON, 'train.py',
                    '--model', model,
                    '--feature_set', feature_arg,
                    '--epochs', str(epochs)
                ]
                
                desc = f"[{current}/{total}] MFCC: {model} + {feature} + {preprocess}"
                output, returncode = run_command(cmd, desc)
                
                # Parse results
                metrics = parse_mfcc_results(output)
                metrics['model'] = model
                metrics['feature_type'] = 'mfcc'
                metrics['feature_set'] = feature
                metrics['preprocessing'] = preprocess
                metrics['status'] = 'success' if returncode == 0 else 'failed'
                
                results_list.append(metrics)
                
                # Print summary
                if metrics['coswara_auc'] and metrics['virufy_auc']:
                    print(f"  -> Coswara AUC: {metrics['coswara_auc']:.4f}, Virufy AUC: {metrics['virufy_auc']:.4f}")
                else:
                    print(f"  -> FAILED or incomplete results")


def run_mel_experiments(epochs, results_list):
    """Run all Mel-spectrogram experiments."""
    print("\n" + "="*60)
    print("PHASE 3: Mel-spectrogram Experiments")
    print(f"Total: {len(MEL_MODELS) * len(PREPROCESSING)} experiments")
    print("="*60)
    
    total = len(MEL_MODELS) * len(PREPROCESSING)
    current = 0
    
    for model in MEL_MODELS:
        for preprocess in PREPROCESSING:
            current += 1
            
            cmd = [
                PYTHON, 'train_mel.py',
                '--model', model,
                '--epochs', str(epochs)
            ]
            
            if preprocess == 'preprocessed':
                cmd.append('--use_clean')
            
            desc = f"[{current}/{total}] Mel: {model} + {preprocess}"
            output, returncode = run_command(cmd, desc)
            
            # Parse results
            metrics = parse_mel_results(output)
            metrics['model'] = model
            metrics['feature_type'] = 'mel_spectrogram'
            metrics['feature_set'] = 'mel'
            metrics['preprocessing'] = preprocess
            metrics['status'] = 'success' if returncode == 0 else 'failed'
            
            results_list.append(metrics)
            
            # Print summary
            if metrics['coswara_auc'] and metrics['virufy_auc']:
                print(f"  -> Coswara AUC: {metrics['coswara_auc']:.4f}, Virufy AUC: {metrics['virufy_auc']:.4f}")
            else:
                print(f"  -> FAILED or incomplete results")


def save_results(results, output_path):
    """Save results to JSON."""
    output = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'mfcc_models': MFCC_MODELS,
            'mfcc_features': MFCC_FEATURES,
            'mel_models': MEL_MODELS,
            'preprocessing': PREPROCESSING,
            'epochs': EPOCHS
        },
        'results': results
    }
    
    Path('results').mkdir(exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")


def print_summary(results):
    """Print summary table of results."""
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    
    # Best by Virufy AUC
    valid = [r for r in results if r.get('virufy_auc') is not None]
    if valid:
        best = max(valid, key=lambda x: x['virufy_auc'])
        print(f"\n🏆 Best Cross-Dataset Generalization (Virufy AUC):")
        print(f"   Model: {best['model']}, Feature: {best['feature_set']}, Preprocess: {best['preprocessing']}")
        print(f"   Coswara AUC: {best['coswara_auc']:.4f}, Virufy AUC: {best['virufy_auc']:.4f}")
    
    # Best by Coswara AUC
    if valid:
        best = max(valid, key=lambda x: x['coswara_auc'] or 0)
        print(f"\n🏆 Best Single-Dataset Performance (Coswara AUC):")
        print(f"   Model: {best['model']}, Feature: {best['feature_set']}, Preprocess: {best['preprocessing']}")
        print(f"   Coswara AUC: {best['coswara_auc']:.4f}, Virufy AUC: {best['virufy_auc']:.4f}")
    
    # Preprocessing comparison
    preprocessed = [r for r in valid if r['preprocessing'] == 'preprocessed']
    raw = [r for r in valid if r['preprocessing'] == 'raw']
    
    if preprocessed and raw:
        avg_preprocess_virufy = sum(r['virufy_auc'] for r in preprocessed) / len(preprocessed)
        avg_raw_virufy = sum(r['virufy_auc'] for r in raw) / len(raw)
        print(f"\n📊 Preprocessing Effect on Virufy AUC:")
        print(f"   Preprocessed avg: {avg_preprocess_virufy:.4f}")
        print(f"   Raw avg: {avg_raw_virufy:.4f}")
        print(f"   Difference: {avg_preprocess_virufy - avg_raw_virufy:+.4f}")
    
    # Statistics
    print(f"\n📈 Statistics:")
    print(f"   Total experiments: {len(results)}")
    print(f"   Successful: {len([r for r in results if r['status'] == 'success'])}")
    print(f"   Failed: {len([r for r in results if r['status'] == 'failed'])}")


def main():
    parser = argparse.ArgumentParser(description='Run complete ablation study')
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs')
    parser.add_argument('--workers', type=int, default=8, help='Preprocessing workers')
    parser.add_argument('--skip_preprocess', action='store_true', help='Skip feature extraction')
    parser.add_argument('--mfcc_only', action='store_true', help='Run only MFCC experiments')
    parser.add_argument('--mel_only', action='store_true', help='Run only Mel experiments')
    parser.add_argument('--output', type=str, default='results/ablation_complete.json')
    
    args = parser.parse_args()
    
    global EPOCHS
    EPOCHS = args.epochs
    
    print("="*60)
    print("COVID-19 Cough Classification - Complete Ablation Study")
    print("="*60)
    print(f"MFCC models: {MFCC_MODELS}")
    print(f"MFCC features: {MFCC_FEATURES}")
    print(f"Mel models: {MEL_MODELS}")
    print(f"Preprocessing: {PREPROCESSING}")
    print(f"Epochs: {EPOCHS}")
    
    total_mfcc = len(MFCC_MODELS) * len(MFCC_FEATURES) * len(PREPROCESSING)
    total_mel = len(MEL_MODELS) * len(PREPROCESSING)
    
    if args.mfcc_only:
        print(f"\nTotal experiments: {total_mfcc} (MFCC only)")
    elif args.mel_only:
        print(f"\nTotal experiments: {total_mel} (Mel only)")
    else:
        print(f"\nTotal experiments: {total_mfcc + total_mel}")
    
    results = []
    
    # Phase 1: Feature extraction
    if not args.skip_preprocess:
        ensure_features_extracted(args.workers)
    
    # Phase 2: MFCC experiments
    if not args.mel_only:
        run_mfcc_experiments(args.epochs, results)
    
    # Phase 3: Mel experiments
    if not args.mfcc_only:
        run_mel_experiments(args.epochs, results)
    
    # Save and summarize
    save_results(results, args.output)
    print_summary(results)
    
    # Phase 4: Generate paper materials and statistical analysis
    print("\n" + "="*60)
    print("Generating paper materials...")
    print("="*60)
    
    try:
        # Run statistical analysis
        subprocess.run([PYTHON, "paper/statistical_analysis.py"], check=True)
        print("\n\u2713 Statistical analysis completed")
        
        # Run paper materials generation
        subprocess.run([PYTHON, "paper/generate_paper_materials.py"], check=True)
        print("\u2713 Paper materials generated")
    except Exception as e:
        print(f"Warning: Could not generate paper materials: {e}")
    
    print("\n" + "="*60)
    print("ABLATION STUDY COMPLETE")
    print("="*60)
    print("\nOutputs:")
    print(f"  - Results: {args.output}")
    print("  - Statistics: results/statistical_analysis.json")
    print("  - Tables: paper/tables/")
    print("  - Figures: paper/figures/")


if __name__ == "__main__":
    main()
