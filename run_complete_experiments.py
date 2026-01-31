"""
Complete experiment runner for academic paper.
Runs all 16 experiments and parses results properly.
"""

import subprocess
import json
import re
from datetime import datetime
from pathlib import Path

# Configuration
PYTHON = r"C:\Dev\anomali\venv\Scripts\python.exe"
FEATURE_SETS = ['baseline', 'delta', 'flatness', 'full']
PREPROCESSING = ['preprocessed', 'raw']
MODELS = ['wider_mlp', 'cnn1d']
EPOCHS = 50

def parse_results(output):
    """Parse training output to extract metrics."""
    results = {
        'coswara_auc': None,
        'coswara_f1': None,
        'coswara_acc': None,
        'coswara_precision': None,
        'coswara_recall': None,
        'virufy_auc': None,
        'virufy_f1': None,
        'virufy_acc': None,
        'virufy_precision': None,
        'virufy_recall': None,
    }
    
    # Parse Test Results (Coswara)
    test_section = re.search(r'Final Test Evaluation.*?Confusion Matrix:', output, re.DOTALL)
    if test_section:
        section = test_section.group(0)
        
        acc = re.search(r'Accuracy:\s+(\d+\.\d+)', section)
        if acc:
            results['coswara_acc'] = float(acc.group(1))
        
        prec = re.search(r'Precision:\s+(\d+\.\d+)', section)
        if prec:
            results['coswara_precision'] = float(prec.group(1))
            
        rec = re.search(r'Recall:\s+(\d+\.\d+)', section)
        if rec:
            results['coswara_recall'] = float(rec.group(1))
        
        f1 = re.search(r'F1 Score:\s+(\d+\.\d+)', section)
        if f1:
            results['coswara_f1'] = float(f1.group(1))
        
        auc = re.search(r'ROC-AUC:\s+(\d+\.\d+)', section)
        if auc:
            results['coswara_auc'] = float(auc.group(1))
    
    # Parse Virufy Results
    virufy_section = re.search(r'External Test Evaluation: Virufy.*?Confusion Matrix \(Virufy\):', output, re.DOTALL)
    if virufy_section:
        section = virufy_section.group(0)
        
        acc = re.search(r'Accuracy:\s+(\d+\.\d+)', section)
        if acc:
            results['virufy_acc'] = float(acc.group(1))
        
        prec = re.search(r'Precision:\s+(\d+\.\d+)', section)
        if prec:
            results['virufy_precision'] = float(prec.group(1))
            
        rec = re.search(r'Recall:\s+(\d+\.\d+)', section)
        if rec:
            results['virufy_recall'] = float(rec.group(1))
        
        f1 = re.search(r'F1 Score:\s+(\d+\.\d+)', section)
        if f1:
            results['virufy_f1'] = float(f1.group(1))
        
        auc = re.search(r'ROC-AUC:\s+(\d+\.\d+)', section)
        if auc:
            results['virufy_auc'] = float(auc.group(1))
    
    return results

def run_experiment(feature_set, preprocessing, model):
    """Run a single experiment."""
    # Build feature set argument
    if preprocessing == 'raw':
        feature_arg = f"{feature_set}_raw"
    else:
        feature_arg = feature_set
    
    cmd = [
        PYTHON, 'train.py',
        '--model', model,
        '--feature_set', feature_arg,
        '--epochs', str(EPOCHS)
    ]
    
    print(f"\n{'='*60}")
    print(f"Experiment: {model.upper()} | {feature_set} | {preprocessing}")
    print(f"Feature set arg: {feature_arg}")
    print('='*60)
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
            cwd=r'C:\Dev\anomali'
        )
        output = result.stdout + result.stderr
        
        # Parse results
        metrics = parse_results(output)
        metrics['status'] = 'success'
        metrics['feature_set'] = feature_set
        metrics['preprocessing'] = preprocessing
        metrics['model'] = model
        
        # Print summary
        if metrics['coswara_auc']:
            print(f"  Coswara AUC: {metrics['coswara_auc']:.4f}")
            print(f"  Virufy AUC:  {metrics['virufy_auc']:.4f}")
        else:
            print("  WARNING: Could not parse results!")
            print(output[-1000:])  # Print last part of output
        
        return metrics
        
    except Exception as e:
        print(f"  ERROR: {e}")
        return {
            'status': 'error',
            'error': str(e),
            'feature_set': feature_set,
            'preprocessing': preprocessing,
            'model': model
        }

def main():
    print("="*80)
    print("COMPLETE EXPERIMENT RUNNER")
    print("="*80)
    print(f"Started: {datetime.now()}")
    print(f"Total experiments: {len(FEATURE_SETS) * len(PREPROCESSING) * len(MODELS)}")
    
    all_results = []
    
    for feature_set in FEATURE_SETS:
        for preprocessing in PREPROCESSING:
            for model in MODELS:
                result = run_experiment(feature_set, preprocessing, model)
                all_results.append(result)
    
    # Save results
    output_data = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'feature_sets': FEATURE_SETS,
            'preprocessing': PREPROCESSING,
            'models': MODELS,
            'epochs': EPOCHS
        },
        'results': all_results
    }
    
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    
    with open(results_dir / 'complete_experiments.json', 'w') as f:
        json.dump(output_data, f, indent=2)
    
    # Print summary tables
    print("\n" + "="*80)
    print("EXPERIMENT RESULTS SUMMARY")
    print("="*80)
    
    # Table 1: Feature Set Comparison (Preprocessed)
    print("\n### TABLE 1: FEATURE SET COMPARISON (Preprocessed Audio) - AUC")
    print("-" * 80)
    print(f"{'Feature Set':<12} | {'Wider MLP':<25} | {'CNN1D':<25}")
    print(f"{'':12} | {'Coswara':>10}  {'Virufy':>10} | {'Coswara':>10}  {'Virufy':>10}")
    print("-" * 80)
    
    for fs in FEATURE_SETS:
        mlp = next((r for r in all_results if r['feature_set'] == fs and 
                    r['preprocessing'] == 'preprocessed' and r['model'] == 'wider_mlp'), None)
        cnn = next((r for r in all_results if r['feature_set'] == fs and 
                    r['preprocessing'] == 'preprocessed' and r['model'] == 'cnn1d'), None)
        
        mlp_cos = f"{mlp['coswara_auc']:.4f}" if mlp and mlp.get('coswara_auc') else "N/A"
        mlp_vir = f"{mlp['virufy_auc']:.4f}" if mlp and mlp.get('virufy_auc') else "N/A"
        cnn_cos = f"{cnn['coswara_auc']:.4f}" if cnn and cnn.get('coswara_auc') else "N/A"
        cnn_vir = f"{cnn['virufy_auc']:.4f}" if cnn and cnn.get('virufy_auc') else "N/A"
        
        print(f"{fs:<12} | {mlp_cos:>10}  {mlp_vir:>10} | {cnn_cos:>10}  {cnn_vir:>10}")
    
    # Table 2: Raw Audio Comparison
    print("\n### TABLE 2: FEATURE SET COMPARISON (Raw Audio) - AUC")
    print("-" * 80)
    print(f"{'Feature Set':<12} | {'Wider MLP':<25} | {'CNN1D':<25}")
    print(f"{'':12} | {'Coswara':>10}  {'Virufy':>10} | {'Coswara':>10}  {'Virufy':>10}")
    print("-" * 80)
    
    for fs in FEATURE_SETS:
        mlp = next((r for r in all_results if r['feature_set'] == fs and 
                    r['preprocessing'] == 'raw' and r['model'] == 'wider_mlp'), None)
        cnn = next((r for r in all_results if r['feature_set'] == fs and 
                    r['preprocessing'] == 'raw' and r['model'] == 'cnn1d'), None)
        
        mlp_cos = f"{mlp['coswara_auc']:.4f}" if mlp and mlp.get('coswara_auc') else "N/A"
        mlp_vir = f"{mlp['virufy_auc']:.4f}" if mlp and mlp.get('virufy_auc') else "N/A"
        cnn_cos = f"{cnn['coswara_auc']:.4f}" if cnn and cnn.get('coswara_auc') else "N/A"
        cnn_vir = f"{cnn['virufy_auc']:.4f}" if cnn and cnn.get('virufy_auc') else "N/A"
        
        print(f"{fs:<12} | {mlp_cos:>10}  {mlp_vir:>10} | {cnn_cos:>10}  {cnn_vir:>10}")
    
    # Table 3: Preprocessing Ablation
    print("\n### TABLE 3: PREPROCESSING ABLATION - AUC")
    print("-" * 90)
    print(f"{'Feature Set':<12} | {'Prep.':<12} | {'Wider MLP':<25} | {'CNN1D':<25}")
    print(f"{'':12} | {'':12} | {'Coswara':>10}  {'Virufy':>10} | {'Coswara':>10}  {'Virufy':>10}")
    print("-" * 90)
    
    for fs in FEATURE_SETS:
        for prep in PREPROCESSING:
            mlp = next((r for r in all_results if r['feature_set'] == fs and 
                        r['preprocessing'] == prep and r['model'] == 'wider_mlp'), None)
            cnn = next((r for r in all_results if r['feature_set'] == fs and 
                        r['preprocessing'] == prep and r['model'] == 'cnn1d'), None)
            
            mlp_cos = f"{mlp['coswara_auc']:.4f}" if mlp and mlp.get('coswara_auc') else "N/A"
            mlp_vir = f"{mlp['virufy_auc']:.4f}" if mlp and mlp.get('virufy_auc') else "N/A"
            cnn_cos = f"{cnn['coswara_auc']:.4f}" if cnn and cnn.get('coswara_auc') else "N/A"
            cnn_vir = f"{cnn['virufy_auc']:.4f}" if cnn and cnn.get('virufy_auc') else "N/A"
            
            print(f"{fs:<12} | {prep:<12} | {mlp_cos:>10}  {mlp_vir:>10} | {cnn_cos:>10}  {cnn_vir:>10}")
    
    # Full detailed table
    print("\n### FULL RESULTS TABLE")
    print("-" * 100)
    print(f"{'Model':<12} | {'Features':<12} | {'Prep.':<12} | {'Cos AUC':>8} | {'Cos F1':>8} | {'Vir AUC':>8} | {'Vir F1':>8}")
    print("-" * 100)
    
    for r in all_results:
        cos_auc = f"{r['coswara_auc']:.4f}" if r.get('coswara_auc') else "N/A"
        cos_f1 = f"{r['coswara_f1']:.4f}" if r.get('coswara_f1') else "N/A"
        vir_auc = f"{r['virufy_auc']:.4f}" if r.get('virufy_auc') else "N/A"
        vir_f1 = f"{r['virufy_f1']:.4f}" if r.get('virufy_f1') else "N/A"
        
        print(f"{r['model']:<12} | {r['feature_set']:<12} | {r['preprocessing']:<12} | {cos_auc:>8} | {cos_f1:>8} | {vir_auc:>8} | {vir_f1:>8}")
    
    print("\n" + "="*80)
    print(f"Results saved to: results/complete_experiments.json")
    print(f"Completed: {datetime.now()}")

if __name__ == '__main__':
    main()
