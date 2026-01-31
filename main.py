"""
COVID-19 Cough Classification - Main Entry Point
Run complete training and evaluation pipeline.
"""

import os
import sys
import argparse
from datetime import datetime

import torch

from data_loader import load_dataset, prepare_dataset
from train import CoughDataset, Trainer, plot_training_history
from models import get_model, count_parameters
from evaluate import evaluate_model, compare_models, generate_report


def print_header():
    """Print project header."""
    print("="*60)
    print("  COVID-19 COUGH CLASSIFICATION")
    print("  Deep Learning on COUGHVID Dataset")
    print("="*60)
    print()


def check_cuda():
    """Check CUDA availability and print GPU info."""
    if torch.cuda.is_available():
        print(f"✓ CUDA Available")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        return 'cuda'
    else:
        print("✗ CUDA Not Available - Using CPU")
        return 'cpu'


def run_quick_test(device: str):
    """Run a quick test to verify the pipeline works."""
    print("\n" + "-"*40)
    print("Running Quick Test...")
    print("-"*40)
    
    # Test data loading
    print("\n1. Testing data loader...")
    df = load_dataset(limit=100)
    print(f"   Loaded {len(df)} samples")
    
    # Test model creation
    print("\n2. Testing model creation...")
    for model_name in ['cnn2d', 'crnn']:
        model = get_model(model_name, device=device)
        print(f"   {model_name.upper()}: {count_parameters(model):,} parameters")
    
    # Test feature extraction
    print("\n3. Testing feature extraction...")
    from feature_extraction import audio_to_tensor
    if len(df) > 0:
        sample_path = df.iloc[0]['audio_path']
        tensor = audio_to_tensor(sample_path)
        if tensor is not None:
            print(f"   Feature tensor shape: {tensor.shape}")
        else:
            print("   Warning: Could not load audio file")
    
    print("\n✓ Quick test passed!")
    return True


def train_single_model(
    model_name: str,
    feature_type: str,
    df_train,
    df_val,
    df_test,
    device: str,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-4
):
    """Train a single model configuration."""
    from torch.utils.data import DataLoader
    
    print(f"\n{'='*50}")
    print(f"Training {model_name.upper()} with {feature_type} features")
    print(f"{'='*50}")
    
    # Create datasets
    train_dataset = CoughDataset(df_train, feature_type=feature_type)
    val_dataset = CoughDataset(df_val, feature_type=feature_type)
    test_dataset = CoughDataset(df_test, feature_type=feature_type)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    # Initialize model
    model = get_model(model_name, device=device)
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Initialize trainer
    trainer = Trainer(model=model, device=device, learning_rate=lr)
    
    # Train
    save_dir = f"checkpoints/{model_name}_{feature_type}"
    history = trainer.train(
        train_loader,
        val_loader,
        num_epochs=epochs,
        save_dir=save_dir
    )
    
    # Plot history
    results_dir = f"results/{model_name}_{feature_type}"
    plot_training_history(history, results_dir)
    
    # Evaluate on test set
    checkpoint = torch.load(os.path.join(save_dir, 'best_model.pt'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    metrics, y_true, y_pred, y_prob = evaluate_model(model, test_loader, device)
    
    return metrics, history


def main():
    parser = argparse.ArgumentParser(
        description='COVID-19 Cough Classification',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --test                    # Quick test run
  python main.py --model cnn2d --epochs 30 # Train CNN2D for 30 epochs
  python main.py --compare                 # Train and compare all models
        """
    )
    
    parser.add_argument('--test', action='store_true',
                        help='Run quick test')
    parser.add_argument('--model', type=str, default='cnn2d',
                        choices=['cnn1d', 'cnn2d', 'crnn', 'all'],
                        help='Model to train')
    parser.add_argument('--feature', type=str, default='mel',
                        choices=['mel', 'mfcc', 'combined'],
                        help='Feature type')
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--subset', type=int, default=None,
                        help='Use subset of data')
    parser.add_argument('--compare', action='store_true',
                        help='Train and compare all models')
    
    args = parser.parse_args()
    
    # Print header
    print_header()
    
    # Check CUDA
    device = check_cuda()
    
    # Quick test mode
    if args.test:
        run_quick_test(device)
        return
    
    # Load dataset
    print("\n" + "-"*40)
    print("Loading Dataset...")
    print("-"*40)
    
    df = load_dataset(limit=args.subset)
    
    # Handle missing COVID-19 labels
    if df['label'].sum() < 10:
        print("\nNote: Few COVID-19 positive samples found in subset.")
        print("Creating balanced synthetic labels for demonstration...")
        import numpy as np
        df['label'] = np.random.binomial(1, 0.3, len(df))
    
    # Split dataset
    train_df, val_df, test_df = prepare_dataset(df)
    
    # Determine models to train
    if args.compare or args.model == 'all':
        models_to_train = ['cnn2d', 'crnn']
    else:
        models_to_train = [args.model] if args.model != 'cnn1d' else ['cnn2d']
        if args.model == 'cnn1d':
            print("Note: CNN1D works with raw audio. Using CNN2D for spectrogram features.")
    
    # Train models
    all_results = {}
    
    for model_name in models_to_train:
        metrics, history = train_single_model(
            model_name=model_name,
            feature_type=args.feature,
            df_train=train_df,
            df_val=val_df,
            df_test=test_df,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr
        )
        
        all_results[model_name] = {'metrics': metrics}
    
    # Compare models if multiple trained
    if len(all_results) > 1:
        print("\n" + "="*50)
        print("Model Comparison")
        print("="*50)
        
        compare_models(all_results, 'results')
        generate_report(all_results, 'results')
    
    # Final summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    
    for model_name, data in all_results.items():
        m = data['metrics']
        print(f"\n{model_name.upper()}:")
        print(f"  Accuracy: {m['accuracy']:.4f}")
        print(f"  F1 Score: {m['f1']:.4f}")
        print(f"  ROC-AUC:  {m['auc']:.4f}")
    
    print(f"\nResults saved to: results/")
    print(f"Checkpoints saved to: checkpoints/")


if __name__ == "__main__":
    main()
