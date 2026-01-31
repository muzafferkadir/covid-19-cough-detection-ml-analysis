"""
COVID-19 Cough Classification - Fast Training with Cached Features
Use this script AFTER running preprocess.py to extract features.
"""

import os
import argparse
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from models import get_model, count_parameters

# Parameters
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50
PATIENCE = 10
CACHE_DIR = Path("cached_features")


class CachedDataset(Dataset):
    """Load pre-processed features from disk with per-sample normalization."""
    
    def __init__(self, files: List[Path], normalize: bool = True):
        self.files = files
        self.normalize = normalize
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        features = data['features'].astype(np.float32)
        
        # Per-sample normalization (zero mean, unit variance)
        # This is more appropriate for spectrograms than global StandardScaler
        if self.normalize:
            mean = features.mean()
            std = features.std()
            if std > 1e-6:
                features = (features - mean) / std
        
        features = torch.FloatTensor(features)
        label = torch.FloatTensor([float(data['label'])])
        return features, label


def load_cached_data(feature_type: str = 'mel', test_size: float = 0.15, val_size: float = 0.15, balance_ratio: float = 3.0):
    """Load cached features and split into train/val/test with balanced undersampling.
    
    Args:
        feature_type: Type of features to load
        test_size: Fraction of data for test set
        val_size: Fraction of data for validation set
        balance_ratio: Max ratio of negative to positive samples (e.g., 3.0 means 3:1)
    """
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
    
    # === BALANCED UNDERSAMPLING ===
    # Separate positive and negative samples
    pos_files = [f for f, l in zip(all_files, labels) if l == 1]
    neg_files = [f for f, l in zip(all_files, labels) if l == 0]
    
    n_pos_total = len(pos_files)
    n_neg_total = len(neg_files)
    print(f"\nOriginal distribution: {n_neg_total} negative, {n_pos_total} positive")
    
    # Undersample negatives to achieve balance_ratio
    max_neg = int(n_pos_total * balance_ratio)
    if n_neg_total > max_neg:
        np.random.seed(42)
        neg_indices = np.random.choice(n_neg_total, max_neg, replace=False)
        neg_files = [neg_files[i] for i in neg_indices]
        print(f"Undersampled negatives: {n_neg_total} → {len(neg_files)} (ratio {balance_ratio}:1)")
    
    # Combine and create labels
    balanced_files = pos_files + neg_files
    balanced_labels = [1] * len(pos_files) + [0] * len(neg_files)
    
    # Shuffle
    combined = list(zip(balanced_files, balanced_labels))
    np.random.seed(42)
    np.random.shuffle(combined)
    balanced_files, balanced_labels = zip(*combined)
    balanced_files = list(balanced_files)
    balanced_labels = list(balanced_labels)
    
    print(f"Balanced dataset: {len(balanced_files)} samples ({sum(balanced_labels)} pos, {len(balanced_labels) - sum(balanced_labels)} neg)")
    
    # Split
    train_val_files, test_files, train_val_labels, test_labels = train_test_split(
        balanced_files, balanced_labels, test_size=test_size, stratify=balanced_labels, random_state=42
    )
    
    val_frac = val_size / (1 - test_size)
    train_files, val_files, train_labels, val_labels = train_test_split(
        train_val_files, train_val_labels, test_size=val_frac, stratify=train_val_labels, random_state=42
    )
    
    # Calculate class weight (should be closer to 1 now)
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


class Trainer:
    """Simplified trainer for cached data."""
    
    def __init__(self, model, device='cuda', lr=LEARNING_RATE, pos_weight=1.0):
        self.model = model.to(device)
        self.device = device
        # Use BCEWithLogitsLoss - pos_weight=1.0 since data is already balanced
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
        self.pos_weight = pos_weight
        # Use AdamW with moderate weight decay
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        self.history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': [], 'val_auc': []}
    
    def _compute_loss(self, logits, targets):
        """Compute BCE with logits loss."""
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
    
    # Create datasets with per-sample normalization
    train_dataset = CachedDataset(train_files, normalize=True)
    val_dataset = CachedDataset(val_files, normalize=True)
    test_dataset = CachedDataset(test_files, normalize=True)
    print("  Using per-sample normalization (zero mean, unit variance)")
    
    # With balanced undersampling, we don't need WeightedRandomSampler as aggressively
    # But we can still use it for extra balance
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
    
    # DataLoaders with persistent workers for speed
    # persistent_workers=True keeps workers alive between epochs (no respawn overhead)
    num_workers = 4
    use_persistent = num_workers > 0
    pin_memory = device == 'cuda'
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=use_persistent, prefetch_factor=2 if num_workers > 0 else None
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=use_persistent, prefetch_factor=2 if num_workers > 0 else None
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=use_persistent, prefetch_factor=2 if num_workers > 0 else None
    )
    print(f"  DataLoader: {num_workers} workers, persistent={use_persistent}")
    
    # Model
    print(f"\nInitializing {args.model.upper()} model...")
    model = get_model(args.model, device=device)
    print(f"Parameters: {count_parameters(model):,}")
    
    # Train - pos_weight=1.0 since data is already balanced via undersampling
    trainer = Trainer(model, device, args.lr, pos_weight=1.0)
    save_dir = f"checkpoints/{args.model}_{args.feature}_cached"
    history = trainer.train(train_loader, val_loader, args.epochs, save_dir=save_dir)
    
    # Final test
    print("\n" + "="*50)
    print("Final Test Evaluation")
    print("="*50)
    
    checkpoint = torch.load(os.path.join(save_dir, 'best_model.pt'), weights_only=True)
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
