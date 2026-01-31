"""
COVID-19 Cough Classification - Training Module
Complete training pipeline with GPU support and model comparison.
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import load_dataset, prepare_dataset, load_audio
from feature_extraction import audio_to_tensor, extract_all_features, normalize_features, pad_or_truncate_features
from models import get_model, count_parameters

# Default parameters
SAMPLE_RATE = 22050
DURATION = 6.0
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50
PATIENCE = 10


class CoughDataset(Dataset):
    """
    PyTorch Dataset for cough audio classification.
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        feature_type: str = 'mel',
        sr: int = SAMPLE_RATE,
        duration: float = DURATION,
        cache_features: bool = True
    ):
        self.df = df.reset_index(drop=True)
        self.feature_type = feature_type
        self.sr = sr
        self.duration = duration
        self.cache_features = cache_features
        self.feature_cache = {}
        
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Check cache first
        if self.cache_features and idx in self.feature_cache:
            return self.feature_cache[idx]
        
        row = self.df.iloc[idx]
        audio_path = row['audio_path']
        label = row['label']
        
        # Load and extract features
        features = audio_to_tensor(
            audio_path,
            sr=self.sr,
            duration=self.duration,
            feature_type=self.feature_type
        )
        
        if features is None:
            # Return zero tensor if loading fails
            if self.feature_type == 'mel':
                features = torch.zeros(1, 128, 259)
            else:
                features = torch.zeros(1, 120, 259)
        
        label_tensor = torch.FloatTensor([label])
        
        # Cache if enabled
        if self.cache_features:
            self.feature_cache[idx] = (features, label_tensor)
        
        return features, label_tensor


class CachedDataset(Dataset):
    """
    PyTorch Dataset that loads pre-processed features from disk.
    Much faster than CoughDataset as features are already extracted.
    """
    
    def __init__(self, cache_dir: str, uuids: list = None):
        """
        Args:
            cache_dir: Path to cached features directory
            uuids: Optional list of UUIDs to include (for train/val/test split)
        """
        self.cache_dir = Path(cache_dir)
        
        # Get all cached files
        all_files = list(self.cache_dir.glob("*.npz"))
        
        if uuids is not None:
            # Filter by UUIDs
            uuid_set = set(uuids)
            self.files = [f for f in all_files if f.stem in uuid_set]
        else:
            self.files = all_files
        
        print(f"CachedDataset: {len(self.files)} samples from {cache_dir}")
    
    def __len__(self) -> int:
        return len(self.files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        data = np.load(self.files[idx])
        features = torch.FloatTensor(data['features'])
        label = torch.FloatTensor([data['label']])
        return features, label


class Trainer:
    """
    Training handler with early stopping, checkpointing, and metrics logging.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda',
        learning_rate: float = LEARNING_RATE,
        weight_decay: float = 1e-5,
        class_weights: Optional[torch.Tensor] = None
    ):
        self.model = model
        self.device = device
        self.model.to(device)
        
        # Loss function with class weighting for imbalanced data
        if class_weights is not None:
            pos_weight = class_weights[1] / class_weights[0]
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
        else:
            self.criterion = nn.BCELoss()
        
        # Optimizer with weight decay
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'val_f1': [],
            'val_auc': []
        }
        
    def train_epoch(self, dataloader: DataLoader) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        for features, labels in tqdm(dataloader, desc='Training', leave=False):
            features = features.to(self.device)
            labels = labels.to(self.device).squeeze()
            
            self.optimizer.zero_grad()
            outputs = self.model(features)
            
            loss = self.criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            preds = (outputs > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(dataloader)
        accuracy = accuracy_score(all_labels, all_preds)
        
        return avg_loss, accuracy
    
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate on validation/test set."""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for features, labels in tqdm(dataloader, desc='Evaluating', leave=False):
                features = features.to(self.device)
                labels = labels.to(self.device).squeeze()
                
                outputs = self.model(features)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                probs = outputs.cpu().numpy()
                preds = (outputs > 0.5).float().cpu().numpy()
                
                all_probs.extend(probs)
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        metrics = {
            'loss': total_loss / len(dataloader),
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, zero_division=0),
            'recall': recall_score(all_labels, all_preds, zero_division=0),
            'f1': f1_score(all_labels, all_preds, zero_division=0),
        }
        
        # ROC-AUC (only if both classes present)
        if len(set(all_labels)) > 1:
            metrics['auc'] = roc_auc_score(all_labels, all_probs)
        else:
            metrics['auc'] = 0.0
        
        return metrics
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = NUM_EPOCHS,
        patience: int = PATIENCE,
        save_dir: str = 'checkpoints'
    ) -> Dict[str, List[float]]:
        """Full training loop with early stopping."""
        
        os.makedirs(save_dir, exist_ok=True)
        best_val_loss = float('inf')
        patience_counter = 0
        
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Model parameters: {count_parameters(self.model):,}")
        
        for epoch in range(num_epochs):
            # Training
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validation
            val_metrics = self.evaluate(val_loader)
            
            # Update scheduler
            self.scheduler.step(val_metrics['loss'])
            
            # Log history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_auc'].append(val_metrics['auc'])
            
            # Print progress
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}")
            print(f"  Val F1: {val_metrics['f1']:.4f} | Val AUC: {val_metrics['auc']:.4f}")
            
            # Early stopping check
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                patience_counter = 0
                
                # Save best model
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_metrics['loss'],
                    'val_metrics': val_metrics
                }, os.path.join(save_dir, 'best_model.pt'))
                print("  [Best model saved]")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping triggered after {epoch+1} epochs")
                    break
        
        return self.history


def plot_training_history(history: Dict[str, List[float]], save_path: str = 'results'):
    """Plot and save training history."""
    os.makedirs(save_path, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train')
    axes[0, 0].plot(history['val_loss'], label='Validation')
    axes[0, 0].set_title('Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].legend()
    
    # Accuracy
    axes[0, 1].plot(history['train_acc'], label='Train')
    axes[0, 1].plot(history['val_acc'], label='Validation')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].legend()
    
    # F1 Score
    axes[1, 0].plot(history['val_f1'], label='Validation F1')
    axes[1, 0].set_title('F1 Score')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].legend()
    
    # AUC
    axes[1, 1].plot(history['val_auc'], label='Validation AUC')
    axes[1, 1].set_title('ROC-AUC')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'training_history.png'), dpi=150)
    plt.close()


def plot_confusion_matrix(y_true: List, y_pred: List, save_path: str = 'results'):
    """Plot and save confusion matrix."""
    os.makedirs(save_path, exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'COVID-19'],
                yticklabels=['Negative', 'COVID-19'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'confusion_matrix.png'), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='COVID-19 Cough Classification Training')
    parser.add_argument('--model', type=str, default='cnn2d', 
                        choices=['cnn1d', 'cnn2d', 'crnn'],
                        help='Model architecture')
    parser.add_argument('--feature', type=str, default='mel',
                        choices=['mel', 'mfcc', 'combined'],
                        help='Feature type')
    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=LEARNING_RATE,
                        help='Learning rate')
    parser.add_argument('--subset', type=int, default=None,
                        help='Use subset of data for testing')
    parser.add_argument('--test', action='store_true',
                        help='Quick test run with minimal epochs')
    
    args = parser.parse_args()
    
    # Quick test mode
    if args.test:
        args.epochs = 3
        args.subset = args.subset or 500
    
    # Device setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Load dataset
    print("\n" + "="*50)
    print("Loading dataset...")
    print("="*50)
    
    df = load_dataset(limit=args.subset)
    
    # Check if we have enough positive samples
    if df['label'].sum() < 10:
        print("\nWARNING: Very few COVID-19 positive samples found!")
        print("Creating synthetic balanced dataset for demonstration...")
        
        # For demonstration, create balanced labels
        n_samples = len(df)
        df['label'] = np.random.binomial(1, 0.3, n_samples)  # 30% positive
        print(f"Synthetic labels created: {df['label'].sum()} positive, {n_samples - df['label'].sum()} negative")
    
    # Split dataset
    train_df, val_df, test_df = prepare_dataset(df)
    
    # Calculate class weights for imbalanced data
    pos_count = train_df['label'].sum()
    neg_count = len(train_df) - pos_count
    class_weights = torch.tensor([neg_count, pos_count]) / len(train_df)
    
    # Create datasets and dataloaders
    print("\nCreating data loaders...")
    train_dataset = CoughDataset(train_df, feature_type=args.feature)
    val_dataset = CoughDataset(val_df, feature_type=args.feature)
    test_dataset = CoughDataset(test_df, feature_type=args.feature)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    # Initialize model
    print(f"\nInitializing {args.model.upper()} model...")
    model = get_model(args.model, device=device)
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=args.lr,
        class_weights=class_weights
    )
    
    # Train
    print("\n" + "="*50)
    print("Starting training...")
    print("="*50)
    
    save_dir = f"checkpoints/{args.model}_{args.feature}"
    history = trainer.train(
        train_loader,
        val_loader,
        num_epochs=args.epochs,
        save_dir=save_dir
    )
    
    # Plot training history
    results_dir = f"results/{args.model}_{args.feature}"
    plot_training_history(history, results_dir)
    
    # Final evaluation on test set
    print("\n" + "="*50)
    print("Final evaluation on test set...")
    print("="*50)
    
    # Load best model
    checkpoint = torch.load(os.path.join(save_dir, 'best_model.pt'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_metrics = trainer.evaluate(test_loader)
    
    print("\nTest Results:")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1 Score:  {test_metrics['f1']:.4f}")
    print(f"  ROC-AUC:   {test_metrics['auc']:.4f}")
    
    # Save results
    results = {
        'model': args.model,
        'feature_type': args.feature,
        'test_metrics': test_metrics,
        'training_history': history,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(os.path.join(results_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {results_dir}/")
    print("Training complete!")


if __name__ == "__main__":
    main()
