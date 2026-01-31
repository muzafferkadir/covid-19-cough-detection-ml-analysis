"""
COVID-19 Cough Classification - Fast Training with Cached Features
Use this script AFTER running preprocess.py to extract features.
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
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from models import get_model, count_parameters

# Parameters
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50
PATIENCE = 10
CACHE_DIR = Path("cached_features")


class CachedDataset(Dataset):
    """Load pre-processed features from disk."""
    
    def __init__(self, files: List[Path]):
        self.files = files
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        features = torch.FloatTensor(data['features'])
        label = torch.FloatTensor([float(data['label'])])
        return features, label


def load_cached_data(feature_type: str = 'mel', test_size: float = 0.15, val_size: float = 0.15):
    """Load cached features and split into train/val/test."""
    cache_dir = CACHE_DIR / feature_type
    
    if not cache_dir.exists():
        raise FileNotFoundError(f"Cache directory not found: {cache_dir}\nRun: python preprocess.py --feature {feature_type}")
    
    # Get all feature files (exclude internal cache files starting with _)
    all_files = [f for f in cache_dir.glob("*.npz") if not f.name.startswith('_')]
    print(f"Found {len(all_files)} cached feature files")
    
    if len(all_files) == 0:
        raise ValueError("No cached files found. Run preprocess.py first.")
    
    # Try to load cached labels index (MUCH faster than reading each file)
    labels_cache = cache_dir / "_labels_index.npz"
    if labels_cache.exists():
        print("Loading labels from cache index (fast)...")
        cached = np.load(labels_cache, allow_pickle=True)
        cached_files = {str(f): l for f, l in zip(cached['files'], cached['labels'])}
        labels = [cached_files.get(str(f), None) for f in all_files]
        
        # Check if all files have cached labels
        if None in labels:
            print("Cache outdated, rebuilding...")
            labels = None
        else:
            print(f"Loaded {len(labels)} labels from cache")
    else:
        labels = None
    
    # If no cache, load labels from each file (slow, but creates cache for next time)
    if labels is None:
        labels = []
        for f in tqdm(all_files, desc="Loading labels (first run only)"):
            data = np.load(f)
            labels.append(int(data['label']))
        
        # Save labels cache for next time
        np.savez(labels_cache, files=np.array([str(f) for f in all_files]), labels=np.array(labels))
        print(f"Labels cache saved to {labels_cache}")
    
    # Split
    train_val_files, test_files, train_val_labels, _ = train_test_split(
        all_files, labels, test_size=test_size, stratify=labels, random_state=42
    )
    
    val_frac = val_size / (1 - test_size)
    train_files, val_files, train_labels, _ = train_test_split(
        train_val_files, train_val_labels, test_size=val_frac, stratify=train_val_labels, random_state=42
    )
    
    # Calculate class weight for imbalanced data
    n_pos = sum(train_labels)
    n_neg = len(train_labels) - n_pos
    pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    
    print(f"\nDataset split:")
    print(f"  Train: {len(train_files)} samples")
    print(f"  Val:   {len(val_files)} samples")
    print(f"  Test:  {len(test_files)} samples")
    print(f"\nClass distribution (train):")
    print(f"  Negative: {n_neg} ({100*n_neg/len(train_labels):.1f}%)")
    print(f"  Positive: {n_pos} ({100*n_pos/len(train_labels):.1f}%)")
    print(f"  Positive class weight: {pos_weight:.2f}")
    
    return train_files, val_files, test_files, train_labels, pos_weight

class FocalLoss(nn.Module):
    """Focal Loss for handling extreme class imbalance.
    
    Down-weights easy examples and focuses on hard, misclassified ones.
    FL(p) = -alpha * (1-p)^gamma * log(p)  for positive class
    """
    def __init__(self, alpha=0.25, gamma=2.0, pos_weight=1.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight
    
    def forward(self, inputs, targets):
        # Clamp to prevent log(0)
        inputs = torch.clamp(inputs, 1e-7, 1 - 1e-7)
        
        # Binary cross entropy components
        bce_pos = -targets * torch.log(inputs)
        bce_neg = -(1 - targets) * torch.log(1 - inputs)
        
        # Focal weights: (1-p)^gamma for positives, p^gamma for negatives
        focal_pos = ((1 - inputs) ** self.gamma) * bce_pos * self.pos_weight
        focal_neg = (inputs ** self.gamma) * bce_neg
        
        # Apply alpha balancing
        loss = self.alpha * focal_pos + (1 - self.alpha) * focal_neg
        return loss.mean()


class Trainer:
    """Simplified trainer for cached data."""
    
    def __init__(self, model, device='cuda', lr=LEARNING_RATE, pos_weight=1.0):
        self.model = model.to(device)
        self.device = device
        # Use BCEWithLogitsLoss with pos_weight for class imbalance
        # This is more numerically stable and properly handles imbalanced classes
        # Model should output raw logits (no sigmoid), loss function handles sigmoid internally
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
        self.pos_weight = pos_weight
        self.optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        self.history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': [], 'val_auc': []}
    
    def _compute_loss(self, logits, targets):
        """Compute BCE with logits loss (sigmoid is applied internally)."""
        return self.criterion(logits, targets)
    
    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0
        all_preds, all_labels = [], []
        
        for features, labels in tqdm(loader, desc='Training', leave=False):
            features = features.to(self.device)
            labels = labels.to(self.device).squeeze()
            
            self.optimizer.zero_grad()
            logits = self.model(features)
            loss = self._compute_loss(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            # Apply sigmoid to logits for prediction
            probs = torch.sigmoid(logits)
            all_preds.extend((probs > 0.5).float().cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        return total_loss / len(loader), accuracy_score(all_labels, all_preds)
    
    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0
        all_preds, all_probs, all_labels = [], [], []
        
        with torch.no_grad():
            for features, labels in loader:
                features = features.to(self.device)
                labels = labels.to(self.device).squeeze()
                
                logits = self.model(features)
                loss = self._compute_loss(logits, labels)
                
                total_loss += loss.item()
                # Apply sigmoid to logits for prediction
                probs = torch.sigmoid(logits)
                all_probs.extend(probs.cpu().numpy())
                all_preds.extend((probs > 0.5).float().cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        metrics = {
            'loss': total_loss / len(loader),
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, zero_division=0),
            'recall': recall_score(all_labels, all_preds, zero_division=0),
            'f1': f1_score(all_labels, all_preds, zero_division=0),
            'auc': roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
        }
        return metrics
    
    def train(self, train_loader, val_loader, epochs=NUM_EPOCHS, patience=PATIENCE, save_dir='checkpoints'):
        os.makedirs(save_dir, exist_ok=True)
        best_loss = float('inf')
        patience_counter = 0
        
        print(f"\n{'='*50}")
        print(f"Starting training ({epochs} epochs)")
        print(f"{'='*50}")
        
        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            self.scheduler.step(val_metrics['loss'])
            
            # Log
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_auc'].append(val_metrics['auc'])
            
            print(f"\nEpoch {epoch+1}/{epochs}")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}")
            print(f"  Val F1: {val_metrics['f1']:.4f} | Val AUC: {val_metrics['auc']:.4f}")
            
            # Early stopping
            if val_metrics['loss'] < best_loss:
                best_loss = val_metrics['loss']
                patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'val_metrics': val_metrics
                }, os.path.join(save_dir, 'best_model.pt'))
                print("  [Best model saved]")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                    break
        
        return self.history


def main():
    parser = argparse.ArgumentParser(description='Fast Training with Cached Features')
    parser.add_argument('--model', type=str, default='cnn2d', 
                        choices=['cnn2d', 'crnn', 'resnet50'],
                        help='Model architecture (resnet50 uses transfer learning)')
    parser.add_argument('--feature', type=str, default='mel', 
                        choices=['mel', 'mfcc', 'scalogram', 'combined'],
                        help='Feature type to use')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    
    args = parser.parse_args()
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load cached data
    print("\nLoading cached features...")
    train_files, val_files, test_files, train_labels, pos_weight = load_cached_data(args.feature)
    
    # Create datasets
    train_dataset = CachedDataset(train_files)
    val_dataset = CachedDataset(val_files)
    test_dataset = CachedDataset(test_files)
    
    # Create WeightedRandomSampler for oversampling minority class
    # This ensures balanced batches during training
    train_labels_tensor = torch.tensor(train_labels, dtype=torch.float32)
    class_counts = torch.tensor([len(train_labels) - sum(train_labels), sum(train_labels)])
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[train_labels_tensor.long()]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    print(f"  Using WeightedRandomSampler for balanced training")
    
    # DataLoaders (fast because data is already processed!)
    # Note: shuffle=False when using sampler
    # On Windows, num_workers>0 can cause slow startup due to spawn method
    # Use persistent_workers to avoid respawning workers each epoch
    num_workers = 0 if os.name == 'nt' else 4  # Windows uses 0 workers (faster for small batches)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, 
                              num_workers=num_workers, pin_memory=(device=='cuda'))
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, 
                            num_workers=num_workers, pin_memory=(device=='cuda'))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, 
                             num_workers=num_workers, pin_memory=(device=='cuda'))
    
    # Model
    print(f"\nInitializing {args.model.upper()} model...")
    model = get_model(args.model, device=device)
    print(f"Parameters: {count_parameters(model):,}")
    
    # Train
    trainer = Trainer(model, device, args.lr, pos_weight=pos_weight)
    save_dir = f"checkpoints/{args.model}_{args.feature}_cached"
    history = trainer.train(train_loader, val_loader, args.epochs, save_dir=save_dir)
    
    # Final test
    print("\n" + "="*50)
    print("Final Test Evaluation")
    print("="*50)
    
    checkpoint = torch.load(os.path.join(save_dir, 'best_model.pt'))
    model.load_state_dict(checkpoint['model_state_dict'])
    test_metrics = trainer.evaluate(test_loader)
    
    print(f"\nTest Results:")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1 Score:  {test_metrics['f1']:.4f}")
    print(f"  ROC-AUC:   {test_metrics['auc']:.4f}")
    
    # Save results
    results_dir = f"results/{args.model}_{args.feature}_cached"
    os.makedirs(results_dir, exist_ok=True)
    
    with open(os.path.join(results_dir, 'results.json'), 'w') as f:
        json.dump({
            'model': args.model,
            'feature': args.feature,
            'test_metrics': test_metrics,
            'timestamp': datetime.now().isoformat()
        }, f, indent=2)
    
    print(f"\nResults saved to {results_dir}/")
    print("Training complete!")


if __name__ == "__main__":
    main()
