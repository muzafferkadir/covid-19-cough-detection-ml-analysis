"""
COVID-19 Detection using Mel Spectrograms + 2D CNN
Train ResNet/CNN on mel spectrogram images.

Usage:
    python preprocess_mel.py --clean             # Extract mel spectrograms first
    python train_mel.py --use_clean              # Train with CLEAN mel spectrograms
    python train_mel.py --model resnet18         # Use ResNet18
    python train_mel.py --model cnn2d            # Use simple 2D CNN
"""

import os
import argparse
import numpy as np
from pathlib import Path
from typing import Tuple
from tqdm import tqdm
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from sklearn.model_selection import train_test_split

# Try to import torchvision for ResNet
try:
    import torchvision.models as models
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False
    print("Warning: torchvision not installed, ResNet models not available")


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Cache directories
CACHE_DIR_COSWARA_MEL = Path("cached_features/coswara_mel")
CACHE_DIR_COSWARA_MEL_CLEAN = Path("cached_features/coswara_mel_clean")
CACHE_DIR_VIRUFY_MEL = Path("cached_features/virufy_mel")
CACHE_DIR_VIRUFY_MEL_CLEAN = Path("cached_features/virufy_mel_clean")


def load_mel_data(cache_dir: Path, dataset_name: str = "dataset") -> Tuple[np.ndarray, np.ndarray]:
    """Load mel spectrograms from cache."""
    
    index_path = cache_dir / '_index.npz'
    if not index_path.exists():
        raise FileNotFoundError(f"Cache not found at {cache_dir}! Run: python preprocess_mel.py")
    
    index = np.load(index_path, allow_pickle=True)
    user_ids = index['user_ids']
    labels = index['labels']
    
    print(f"Loading {dataset_name} mel spectrograms: {len(user_ids)} samples")
    
    mel_list = []
    label_list = []
    
    for i, user_id in enumerate(tqdm(user_ids, desc=f"Loading {dataset_name}")):
        cache_file = cache_dir / f"{user_id}.npz"
        if not cache_file.exists():
            continue
        
        data = np.load(cache_file)
        mel_list.append(data['mel'])
        label_list.append(labels[i])
    
    X = np.array(mel_list)
    y = np.array(label_list)
    
    print(f"  Loaded: {len(X)} samples")
    print(f"  Shape: {X.shape} (samples, n_mels, time_frames)")
    print(f"  Positive: {y.sum()}, Negative: {len(y) - y.sum()}")
    
    return X, y


class CNN2D(nn.Module):
    """Simple 2D CNN for mel spectrogram classification."""
    
    def __init__(self, n_mels: int = 128, n_frames: int = 216):
        super(CNN2D, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1: 128x216 -> 64x108
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Block 2: 64x108 -> 32x54
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Block 3: 32x54 -> 16x27
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Block 4: 16x27 -> 8x13
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Global Average Pooling
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )
    
    def forward(self, x):
        # x shape: (batch, 1, n_mels, n_frames)
        x = self.features(x)
        x = self.classifier(x)
        return x.squeeze(-1)


class ResNetClassifier(nn.Module):
    """ResNet-based classifier for mel spectrograms."""
    
    def __init__(self, model_name: str = 'resnet18', pretrained: bool = True):
        super(ResNetClassifier, self).__init__()
        
        if not HAS_TORCHVISION:
            raise ImportError("torchvision required for ResNet models")
        
        # Load pretrained model
        if model_name == 'resnet18':
            self.backbone = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        elif model_name == 'resnet34':
            self.backbone = models.resnet34(weights='IMAGENET1K_V1' if pretrained else None)
        elif model_name == 'resnet50':
            self.backbone = models.resnet50(weights='IMAGENET1K_V1' if pretrained else None)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Modify first conv layer to accept 1 channel (grayscale mel spectrogram)
        # Original: Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Replace classifier
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 1)
        )
    
    def forward(self, x):
        # x shape: (batch, 1, n_mels, n_frames)
        x = self.backbone(x)
        return x.squeeze(-1)


class MelDataset(Dataset):
    """Dataset for mel spectrograms."""
    
    def __init__(self, mels: np.ndarray, labels: np.ndarray):
        # Add channel dimension: (N, H, W) -> (N, 1, H, W)
        self.mels = torch.FloatTensor(mels).unsqueeze(1)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.mels[idx], self.labels[idx]


def get_model(model_name: str, n_mels: int = 128, n_frames: int = 216):
    """Create model by name."""
    if model_name == 'cnn2d':
        return CNN2D(n_mels, n_frames)
    elif model_name in ['resnet18', 'resnet34', 'resnet50']:
        return ResNetClassifier(model_name, pretrained=True)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def train_model(X: np.ndarray, y: np.ndarray, model_name: str = 'cnn2d',
                epochs: int = 50, batch_size: int = 32, lr: float = 1e-4,
                X_external: np.ndarray = None, y_external: np.ndarray = None,
                external_name: str = None, save_path: str = None):
    """Train 2D CNN on mel spectrograms."""
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    print(f"Model: {model_name.upper()}")
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
    
    print(f"\nData split:")
    print(f"  Train: {len(X_train)} (pos: {int(y_train.sum())})")
    print(f"  Val:   {len(X_val)} (pos: {int(y_val.sum())})")
    print(f"  Test:  {len(X_test)} (pos: {int(y_test.sum())})")
    
    # Create datasets
    train_dataset = MelDataset(X_train, y_train)
    val_dataset = MelDataset(X_val, y_val)
    test_dataset = MelDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Model
    n_mels, n_frames = X.shape[1], X.shape[2]
    model = get_model(model_name, n_mels, n_frames).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Class weights for imbalanced data
    pos_weight = torch.tensor([(len(y) - y.sum()) / y.sum()]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    print(f"\n{'='*50}")
    print(f"Training ({epochs} epochs)")
    print(f"{'='*50}")
    
    best_val_auc = 0
    patience = 15
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0
        
        for mels, labels in train_loader:
            mels = mels.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(mels)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validate
        model.eval()
        val_probs, val_labels_list = [], []
        
        with torch.no_grad():
            for mels, labels in val_loader:
                mels = mels.to(device)
                outputs = model(mels)
                probs = torch.sigmoid(outputs)
                val_probs.extend(probs.cpu().numpy())
                val_labels_list.extend(labels.numpy())
        
        val_preds = [1 if p > 0.5 else 0 for p in val_probs]
        val_acc = accuracy_score(val_labels_list, val_preds)
        val_f1 = f1_score(val_labels_list, val_preds, zero_division=0)
        val_auc = roc_auc_score(val_labels_list, val_probs) if len(set(val_labels_list)) > 1 else 0.0
        
        scheduler.step(val_auc)
        
        print(f"Epoch {epoch+1:2d}/{epochs} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | Val AUC: {val_auc:.4f}", end="")
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
            print(" [BEST]")
        else:
            patience_counter += 1
            print()
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    # Load best model
    if best_model_state:
        model.load_state_dict(best_model_state)
    
    # Test evaluation
    print(f"\n{'='*50}")
    print("Test Evaluation (Coswara)")
    print(f"{'='*50}")
    
    model.eval()
    test_probs, test_labels_list = [], []
    
    with torch.no_grad():
        for mels, labels in test_loader:
            mels = mels.to(device)
            outputs = model(mels)
            probs = torch.sigmoid(outputs)
            test_probs.extend(probs.cpu().numpy())
            test_labels_list.extend(labels.numpy())
    
    test_preds = [1 if p > 0.5 else 0 for p in test_probs]
    
    test_acc = accuracy_score(test_labels_list, test_preds)
    test_prec = precision_score(test_labels_list, test_preds, zero_division=0)
    test_rec = recall_score(test_labels_list, test_preds, zero_division=0)
    test_f1 = f1_score(test_labels_list, test_preds, zero_division=0)
    test_auc = roc_auc_score(test_labels_list, test_probs)
    
    print(f"\nTest Results:")
    print(f"  Accuracy:  {test_acc:.4f}")
    print(f"  Precision: {test_prec:.4f}")
    print(f"  Recall:    {test_rec:.4f}")
    print(f"  F1 Score:  {test_f1:.4f}")
    print(f"  ROC-AUC:   {test_auc:.4f}")
    
    cm = confusion_matrix(test_labels_list, test_preds)
    print(f"\nConfusion Matrix:")
    print(f"  TN: {cm[0,0]:4d} | FP: {cm[0,1]:4d}")
    print(f"  FN: {cm[1,0]:4d} | TP: {cm[1,1]:4d}")
    
    results = {
        'accuracy': test_acc,
        'precision': test_prec,
        'recall': test_rec,
        'f1': test_f1,
        'auc': test_auc
    }
    
    # External test (Virufy)
    if X_external is not None and y_external is not None:
        print(f"\n{'='*50}")
        print(f"External Test: {external_name or 'Virufy'}")
        print(f"{'='*50}")
        
        ext_dataset = MelDataset(X_external, y_external)
        ext_loader = DataLoader(ext_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        ext_probs, ext_labels_list = [], []
        
        with torch.no_grad():
            for mels, labels in ext_loader:
                mels = mels.to(device)
                outputs = model(mels)
                probs = torch.sigmoid(outputs)
                ext_probs.extend(probs.cpu().numpy())
                ext_labels_list.extend(labels.numpy())
        
        ext_preds = [1 if p > 0.5 else 0 for p in ext_probs]
        
        ext_acc = accuracy_score(ext_labels_list, ext_preds)
        ext_prec = precision_score(ext_labels_list, ext_preds, zero_division=0)
        ext_rec = recall_score(ext_labels_list, ext_preds, zero_division=0)
        ext_f1 = f1_score(ext_labels_list, ext_preds, zero_division=0)
        ext_auc = roc_auc_score(ext_labels_list, ext_probs)
        
        print(f"\n{external_name} Results:")
        print(f"  Samples:   {len(ext_labels_list)} (pos: {sum(ext_labels_list)}, neg: {len(ext_labels_list) - sum(ext_labels_list)})")
        print(f"  Accuracy:  {ext_acc:.4f}")
        print(f"  Precision: {ext_prec:.4f}")
        print(f"  Recall:    {ext_rec:.4f}")
        print(f"  F1 Score:  {ext_f1:.4f}")
        print(f"  ROC-AUC:   {ext_auc:.4f}")
        
        cm_ext = confusion_matrix(ext_labels_list, ext_preds)
        print(f"\nConfusion Matrix ({external_name}):")
        print(f"  TN: {cm_ext[0,0]:4d} | FP: {cm_ext[0,1]:4d}")
        print(f"  FN: {cm_ext[1,0]:4d} | TP: {cm_ext[1,1]:4d}")
        
        results['external_auc'] = ext_auc
        results['external_f1'] = ext_f1
        results['external_acc'] = ext_acc
    
    # Save model
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': model.state_dict(),
            'model_name': model_name,
            'results': results
        }, save_path)
        print(f"\nModel saved to {save_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Train 2D CNN on mel spectrograms')
    parser.add_argument('--model', type=str, default='cnn2d',
                        choices=['cnn2d', 'resnet18', 'resnet34', 'resnet50'],
                        help='Model architecture')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--use_clean', action='store_true',
                        help='Use CLEAN preprocessed mel spectrograms')
    parser.add_argument('--test_dataset', type=str, choices=['coswara', 'virufy'], default='virufy',
                        help='External test dataset')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--compare_all', action='store_true', help='Compare all 2D models')
    
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    # Determine cache directories
    if args.use_clean:
        coswara_cache = CACHE_DIR_COSWARA_MEL_CLEAN
        virufy_cache = CACHE_DIR_VIRUFY_MEL_CLEAN
        mode = "CLEAN"
    else:
        coswara_cache = CACHE_DIR_COSWARA_MEL
        virufy_cache = CACHE_DIR_VIRUFY_MEL
        mode = "RAW"
    
    print("="*60)
    print("COVID-19 Mel Spectrogram Classification")
    print("="*60)
    print(f"Audio preprocessing: {mode}")
    print(f"Model: {args.model}")
    
    # Load data
    X, y = load_mel_data(coswara_cache, "Coswara")
    
    # Load external test data
    X_external, y_external = None, None
    external_name = None
    
    if args.test_dataset == 'virufy':
        try:
            X_external, y_external = load_mel_data(virufy_cache, "Virufy")
            external_name = f"Virufy ({mode})"
        except FileNotFoundError as e:
            print(f"Warning: {e}")
    
    if args.compare_all:
        models_to_test = ['cnn2d', 'resnet18']
        results = []
        
        for model_name in models_to_test:
            set_seed(args.seed)
            print(f"\n{'='*60}")
            print(f"Training: {model_name.upper()}")
            print(f"{'='*60}")
            
            save_path = f"checkpoints/{model_name}_mel/best_model.pt"
            result = train_model(X, y, model_name=model_name,
                               epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                               X_external=X_external, y_external=y_external,
                               external_name=external_name, save_path=save_path)
            results.append((model_name, result))
        
        # Summary
        print(f"\n{'='*60}")
        print("MODEL COMPARISON SUMMARY (Mel Spectrogram)")
        print(f"{'='*60}")
        
        if X_external is not None:
            print(f"{'Model':<15} {'Coswara AUC':>12} {'Virufy AUC':>12} {'Virufy F1':>10}")
            print("-" * 55)
            for name, res in results:
                ext_auc = res.get('external_auc', 0)
                ext_f1 = res.get('external_f1', 0)
                print(f"{name:<15} {res['auc']:>12.4f} {ext_auc:>12.4f} {ext_f1:>10.4f}")
    else:
        save_path = f"checkpoints/{args.model}_mel/best_model.pt"
        train_model(X, y, model_name=args.model,
                   epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                   X_external=X_external, y_external=y_external,
                   external_name=external_name, save_path=save_path)


if __name__ == "__main__":
    main()
