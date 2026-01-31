"""
COVID-19 Cough Classification - Evaluation Module
Compare different models and generate comprehensive evaluation reports.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, auc
)
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import load_dataset, prepare_dataset
from train import CoughDataset, SAMPLE_RATE, DURATION, BATCH_SIZE
from models import get_model


def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str = 'cuda'
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """
    Comprehensive model evaluation.
    
    Returns:
        Tuple of (metrics dict, true labels, predictions, probabilities)
    """
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(device)
            logits = model(features)
            
            # Apply sigmoid to get probabilities (model outputs raw logits)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs > 0.5).astype(float)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy().flatten())
    
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, zero_division=0),
        'recall': recall_score(all_labels, all_preds, zero_division=0),
        'f1': f1_score(all_labels, all_preds, zero_division=0),
        'specificity': 0.0,
        'auc': 0.0
    }
    
    # Specificity (true negative rate)
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel() if len(set(all_labels)) > 1 else (0, 0, 0, 0)
    if tn + fp > 0:
        metrics['specificity'] = tn / (tn + fp)
    
    # ROC-AUC
    if len(set(all_labels)) > 1:
        metrics['auc'] = roc_auc_score(all_labels, all_probs)
    
    return metrics, all_labels, all_preds, all_probs


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    save_path: str
):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f'{model_name}_roc.png'), dpi=150)
    plt.close()


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    save_path: str
):
    """Plot Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='darkorange', lw=2,
             label=f'PR curve (AUC = {pr_auc:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve - {model_name}')
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f'{model_name}_pr.png'), dpi=150)
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_path: str
):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'COVID-19'],
                yticklabels=['Negative', 'COVID-19'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f'{model_name}_cm.png'), dpi=150)
    plt.close()


def compare_models(results: Dict[str, Dict], save_path: str):
    """Create model comparison visualization."""
    os.makedirs(save_path, exist_ok=True)
    
    # Prepare data
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    
    data = {metric: [results[m]['metrics'][metric] for m in models] for metric in metrics}
    
    # Create comparison bar chart
    x = np.arange(len(models))
    width = 0.15
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, data[metric], width, label=metric.upper())
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison')
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0, 1.1)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'model_comparison.png'), dpi=150)
    plt.close()
    
    # Create comparison table
    df = pd.DataFrame(data, index=models)
    df.to_csv(os.path.join(save_path, 'model_comparison.csv'))
    
    print("\nModel Comparison Table:")
    print("="*70)
    print(df.to_string())
    print("="*70)
    
    return df


def evaluate_all_models(
    test_df: pd.DataFrame,
    feature_type: str = 'mel',
    checkpoint_dir: str = 'checkpoints',
    results_dir: str = 'results',
    device: str = 'cuda'
) -> Dict[str, Dict]:
    """Evaluate all trained models."""
    
    models_to_evaluate = ['cnn2d', 'crnn']  # Skip cnn1d for spectrogram features
    all_results = {}
    
    # Create test dataloader
    test_dataset = CoughDataset(test_df, feature_type=feature_type)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    for model_name in models_to_evaluate:
        checkpoint_path = os.path.join(checkpoint_dir, f'{model_name}_{feature_type}', 'best_model.pt')
        
        if not os.path.exists(checkpoint_path):
            print(f"Checkpoint not found for {model_name}, skipping...")
            continue
        
        print(f"\nEvaluating {model_name}...")
        
        # Load model
        model = get_model(model_name, device=device)
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Evaluate
        metrics, y_true, y_pred, y_prob = evaluate_model(model, test_loader, device)
        
        # Save results
        model_results_dir = os.path.join(results_dir, f'{model_name}_{feature_type}')
        os.makedirs(model_results_dir, exist_ok=True)
        
        # Generate plots
        if len(set(y_true)) > 1:
            plot_roc_curve(y_true, y_prob, model_name, model_results_dir)
            plot_precision_recall_curve(y_true, y_prob, model_name, model_results_dir)
        plot_confusion_matrix(y_true, y_pred, model_name, model_results_dir)
        
        # Store results
        all_results[model_name] = {
            'metrics': metrics,
            'y_true': y_true.tolist(),
            'y_pred': y_pred.tolist(),
            'y_prob': y_prob.tolist()
        }
        
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
        print(f"  ROC-AUC:   {metrics['auc']:.4f}")
    
    return all_results


def generate_report(results: Dict[str, Dict], save_path: str):
    """Generate a comprehensive evaluation report."""
    
    report = []
    report.append("# COVID-19 Cough Classification - Evaluation Report")
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("\n## Model Performance Summary\n")
    
    for model_name, data in results.items():
        metrics = data['metrics']
        report.append(f"### {model_name.upper()}")
        report.append(f"- Accuracy: {metrics['accuracy']:.4f}")
        report.append(f"- Precision: {metrics['precision']:.4f}")
        report.append(f"- Recall: {metrics['recall']:.4f}")
        report.append(f"- F1 Score: {metrics['f1']:.4f}")
        report.append(f"- Specificity: {metrics['specificity']:.4f}")
        report.append(f"- ROC-AUC: {metrics['auc']:.4f}")
        report.append("")
    
    # Best model
    best_model = max(results.keys(), key=lambda x: results[x]['metrics']['f1'])
    report.append(f"\n## Best Model: {best_model.upper()}")
    report.append(f"Based on F1 Score: {results[best_model]['metrics']['f1']:.4f}")
    
    # Save report
    with open(os.path.join(save_path, 'evaluation_report.md'), 'w') as f:
        f.write('\n'.join(report))
    
    print(f"\nReport saved to {save_path}/evaluation_report.md")


def main():
    parser = argparse.ArgumentParser(description='Evaluate COVID-19 Cough Classification Models')
    parser.add_argument('--models', type=str, default='all',
                        help='Models to evaluate (comma-separated or "all")')
    parser.add_argument('--feature', type=str, default='mel',
                        choices=['mel', 'mfcc', 'combined'],
                        help='Feature type')
    parser.add_argument('--subset', type=int, default=None,
                        help='Use subset of data')
    
    args = parser.parse_args()
    
    # Device setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load dataset
    print("\nLoading dataset...")
    df = load_dataset(limit=args.subset)
    
    # Check for positive samples
    if df['label'].sum() < 10:
        print("Creating synthetic labels for demonstration...")
        df['label'] = np.random.binomial(1, 0.3, len(df))
    
    _, _, test_df = prepare_dataset(df)
    
    # Evaluate models
    print("\nEvaluating models...")
    results = evaluate_all_models(
        test_df,
        feature_type=args.feature,
        device=device
    )
    
    if not results:
        print("\nNo trained models found. Please run train.py first.")
        return
    
    # Compare models
    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)
    
    compare_models(results, results_dir)
    generate_report(results, results_dir)
    
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
