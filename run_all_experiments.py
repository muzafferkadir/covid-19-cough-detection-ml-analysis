"""
Run all experiments and save results to JSON for academic paper.
Tests: 4 feature sets × 2 preprocessing modes × 2 models = 16 experiments
"""

import subprocess
import json
import re
from datetime import datetime
from pathlib import Path

# Configurations
FEATURE_SETS = ['baseline', 'delta', 'flatness', 'full']
PREPROCESSING = ['preprocessed', 'raw']  # '' or '_raw' suffix
MODELS = ['wider_mlp', 'cnn1d']
EPOCHS = 50

def parse_training_output(output: str) -> dict:
    """Parse training output to extract metrics."""
    result = {
        'coswara_auc': None,
        'coswara_f1': None,
        'coswara_acc': None,
        'virufy_auc': None,
        'virufy_f1': None,
    }
    
    # Look for test results
    # Pattern: Test AUC: 0.7234, F1: 0.6543, Accuracy: 0.7123
    test_match = re.search(r'Test AUC:\s*([\d.]+).*?F1:\s*([\d.]+).*?Accuracy:\s*([\d.]+)', output)
    if test_match:
        result['coswara_auc'] = float(test_match.group(1))
        result['coswara_f1'] = float(test_match.group(2))
        result['coswara_acc'] = float(test_match.group(3))
    
    # Look for external (Virufy) results
    # Pattern: External Test (Virufy) - AUC: 0.7234, F1: 0.6543
    ext_match = re.search(r'External.*?AUC:\s*([\d.]+).*?F1:\s*([\d.]+)', output)
    if ext_match:
        result['virufy_auc'] = float(ext_match.group(1))
        result['virufy_f1'] = float(ext_match.group(2))
    
    return result


def run_experiment(feature_set: str, preprocessing: str, model: str) -> dict:
    """Run a single experiment and return results."""
    
    # Build feature set name
    if preprocessing == 'raw':
        fs_name = f"{feature_set}_raw"
    else:
        fs_name = feature_set
    
    print(f"\n{'='*60}")
    print(f"Experiment: {model.upper()} | {feature_set} | {preprocessing}")
    print(f"Feature set arg: {fs_name}")
    print('='*60)
    
    # Use the venv Python directly
    python_exe = r"C:\Dev\anomali\venv\Scripts\python.exe"
    
    cmd = [
        python_exe, "train.py",
        "--feature_set", fs_name,
        "--model", model,
        "--epochs", str(EPOCHS)
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        output = result.stdout + result.stderr
        print(output[-2000:] if len(output) > 2000 else output)  # Print last 2000 chars
        
        metrics = parse_training_output(output)
        metrics['status'] = 'success'
        metrics['feature_set'] = feature_set
        metrics['preprocessing'] = preprocessing
        metrics['model'] = model
        
        return metrics
        
    except subprocess.TimeoutExpired:
        return {
            'status': 'timeout',
            'feature_set': feature_set,
            'preprocessing': preprocessing,
            'model': model
        }
    except Exception as e:
        return {
            'status': 'error',
            'error': str(e),
            'feature_set': feature_set,
            'preprocessing': preprocessing,
            'model': model
        }


def main():
    print("="*80)
    print("COVID-19 COUGH CLASSIFICATION - ALL EXPERIMENTS")
    print("="*80)
    print(f"Feature Sets: {FEATURE_SETS}")
    print(f"Preprocessing: {PREPROCESSING}")
    print(f"Models: {MODELS}")
    print(f"Total experiments: {len(FEATURE_SETS) * len(PREPROCESSING) * len(MODELS)}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    all_results = []
    
    for feature_set in FEATURE_SETS:
        for preprocessing in PREPROCESSING:
            for model in MODELS:
                result = run_experiment(feature_set, preprocessing, model)
                all_results.append(result)
                
                # Save intermediate results
                with open('results/all_experiments.json', 'w') as f:
                    json.dump(all_results, f, indent=2)
    
    # Generate summary tables
    print("\n" + "="*80)
    print("EXPERIMENT RESULTS SUMMARY")
    print("="*80)
    
    # Table 1: Feature Set Comparison (Preprocessed only)
    print("\n### TABLE 1: FEATURE SET COMPARISON (Preprocessed Audio)")
    print("-"*80)
    print(f"{'Feature Set':<12} | {'Wider MLP':<25} | {'CNN1D':<25}")
    print(f"{'':12} | {'Coswara':>10} {'Virufy':>12} | {'Coswara':>10} {'Virufy':>12}")
    print("-"*80)
    
    for fs in FEATURE_SETS:
        mlp = next((r for r in all_results if r['feature_set']==fs and r['preprocessing']=='preprocessed' and r['model']=='wider_mlp'), {})
        cnn = next((r for r in all_results if r['feature_set']==fs and r['preprocessing']=='preprocessed' and r['model']=='cnn1d'), {})
        
        mlp_cos = f"{mlp.get('coswara_auc', 0):.4f}" if mlp.get('coswara_auc') else "N/A"
        mlp_vir = f"{mlp.get('virufy_auc', 0):.4f}" if mlp.get('virufy_auc') else "N/A"
        cnn_cos = f"{cnn.get('coswara_auc', 0):.4f}" if cnn.get('coswara_auc') else "N/A"
        cnn_vir = f"{cnn.get('virufy_auc', 0):.4f}" if cnn.get('virufy_auc') else "N/A"
        
        print(f"{fs:<12} | {mlp_cos:>10} {mlp_vir:>12} | {cnn_cos:>10} {cnn_vir:>12}")
    
    # Table 2: Preprocessing Ablation (Delta only)
    print("\n### TABLE 2: PREPROCESSING ABLATION (Delta Feature Set)")
    print("-"*80)
    print(f"{'Preprocessing':<15} | {'Wider MLP':<25} | {'CNN1D':<25}")
    print(f"{'':15} | {'Coswara':>10} {'Virufy':>12} | {'Coswara':>10} {'Virufy':>12}")
    print("-"*80)
    
    for prep in PREPROCESSING:
        mlp = next((r for r in all_results if r['feature_set']=='delta' and r['preprocessing']==prep and r['model']=='wider_mlp'), {})
        cnn = next((r for r in all_results if r['feature_set']=='delta' and r['preprocessing']==prep and r['model']=='cnn1d'), {})
        
        mlp_cos = f"{mlp.get('coswara_auc', 0):.4f}" if mlp.get('coswara_auc') else "N/A"
        mlp_vir = f"{mlp.get('virufy_auc', 0):.4f}" if mlp.get('virufy_auc') else "N/A"
        cnn_cos = f"{cnn.get('coswara_auc', 0):.4f}" if cnn.get('coswara_auc') else "N/A"
        cnn_vir = f"{cnn.get('virufy_auc', 0):.4f}" if cnn.get('virufy_auc') else "N/A"
        
        print(f"{prep:<15} | {mlp_cos:>10} {mlp_vir:>12} | {cnn_cos:>10} {cnn_vir:>12}")
    
    # Save final results
    output = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'feature_sets': FEATURE_SETS,
            'preprocessing': PREPROCESSING,
            'models': MODELS,
            'epochs': EPOCHS
        },
        'results': all_results
    }
    
    with open('results/all_experiments.json', 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n\nResults saved to: results/all_experiments.json")
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
