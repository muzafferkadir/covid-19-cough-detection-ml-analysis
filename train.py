"""
COVID-19 Detection using Coswara and Virufy Datasets
Fast training using pre-extracted audio features.

Usage:
    python preprocess.py              # Extract Coswara features (run once)
    python preprocess_virufy.py       # Extract Virufy features (run once)
    
    # Train and test on Coswara
    python train.py --sounds cough-heavy --epochs 50
    
    # Train on Coswara, Test on Virufy (cross-dataset evaluation)
    python train.py --sounds cough-heavy --test_dataset virufy
    
    # Compare all models
    python train.py --compare_all
"""

import os
import argparse
import numpy as np
from pathlib import Path
from typing import List, Tuple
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
from sklearn.preprocessing import StandardScaler


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Parameters
CACHE_DIR_COSWARA = Path("cached_features/coswara")
CACHE_DIR_COSWARA_CLEAN = Path("cached_features/coswara_clean")
CACHE_DIR_VIRUFY = Path("cached_features/virufy")
CACHE_DIR_VIRUFY_CLEAN = Path("cached_features/virufy_clean")

# Available sound types
SOUND_TYPES = [
    'cough-heavy', 'cough-shallow', 
    'breathing-deep', 'breathing-shallow',
    'vowel-a', 'vowel-e', 'vowel-o',
    'counting-normal', 'counting-fast'
]

# Virufy only has cough
VIRUFY_SOUND_TYPES = ['cough']


def load_cached_data(cache_dir: Path = CACHE_DIR_COSWARA, sound_types: List[str] = None, 
                     dataset_name: str = "coswara") -> Tuple[np.ndarray, np.ndarray]:
    """Load cached features for specified sound types."""
    
    if sound_types is None:
        sound_types = ['cough-heavy'] if dataset_name == 'coswara' else ['cough']
    
    # Load index
    index_path = cache_dir / '_index.npz'
    if not index_path.exists():
        raise FileNotFoundError(f"Cache not found at {cache_dir}! Run: python preprocess.py or python preprocess_virufy.py")
    
    index = np.load(index_path, allow_pickle=True)
    user_ids = index['user_ids']
    labels = index['labels']
    available_sounds = index['available_sounds']
    
    print(f"Loaded {dataset_name} index: {len(user_ids)} samples")
    print(f"Requested sounds: {sound_types}")
    
    # Filter users who have all requested sound types
    features_list = []
    labels_list = []
    
    for i, user_id in enumerate(tqdm(user_ids, desc=f"Loading {dataset_name} features")):
        user_sounds = set(available_sounds[i])
        
        # Check if all requested sounds are available
        if not all(s in user_sounds for s in sound_types):
            continue
        
        # Load features
        cache_file = cache_dir / f"{user_id}.npz"
        if not cache_file.exists():
            continue
            
        data = np.load(cache_file)
        
        # Concatenate features from all sound types
        user_features = []
        for sound in sound_types:
            if sound in data.files:
                user_features.append(data[sound])
        
        if not user_features:
            continue
            
        combined = np.concatenate(user_features)
        features_list.append(combined)
        labels_list.append(labels[i])
    
    X = np.array(features_list)
    y = np.array(labels_list)
    
    print(f"\nLoaded {len(X)} samples from {dataset_name}")
    print(f"  Feature size: {X.shape[1]} ({len(sound_types)} x 26)")
    print(f"  Positive: {y.sum()}")
    print(f"  Negative: {len(y) - y.sum()}")
    
    return X, y


def load_virufy_data(sound_types: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Load Virufy cached features (only cough available)."""
    # Virufy always uses 'cough' regardless of requested sound types
    return load_cached_data(CACHE_DIR_VIRUFY, ['cough'], dataset_name="virufy")


class MLP(nn.Module):
    """Simple MLP for classification."""
    
    def __init__(self, input_size: int = 26):
        super(MLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, x):
        return self.network(x).squeeze(-1)


class WiderMLP(nn.Module):
    """Wider MLP with more neurons."""
    
    def __init__(self, input_size: int = 26):
        super(WiderMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    
    def forward(self, x):
        return self.network(x).squeeze(-1)


class CNN1D(nn.Module):
    """1D CNN treating each sound type's features as a channel."""
    
    def __init__(self, input_size: int = 26, num_sounds: int = 1):
        super(CNN1D, self).__init__()
        self.num_sounds = num_sounds
        self.features_per_sound = input_size // num_sounds
        
        self.conv = nn.Sequential(
            nn.Conv1d(num_sounds, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8)
        )
        
        self.fc = nn.Sequential(
            nn.Linear(128 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, x):
        # Reshape: (batch, features) -> (batch, num_sounds, features_per_sound)
        batch_size = x.size(0)
        x = x.view(batch_size, self.num_sounds, self.features_per_sound)
        x = self.conv(x)
        x = x.view(batch_size, -1)
        return self.fc(x).squeeze(-1)


class LSTM(nn.Module):
    """LSTM treating each sound type as a time step."""
    
    def __init__(self, input_size: int = 26, num_sounds: int = 1):
        super(LSTM, self).__init__()
        self.num_sounds = num_sounds
        self.features_per_sound = input_size // num_sounds
        
        self.lstm = nn.LSTM(
            input_size=self.features_per_sound,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.3,
            bidirectional=True
        )
        
        self.fc = nn.Sequential(
            nn.Linear(256, 128),  # 128*2 for bidirectional
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )
    
    def forward(self, x):
        batch_size = x.size(0)
        # Reshape: (batch, features) -> (batch, num_sounds, features_per_sound)
        x = x.view(batch_size, self.num_sounds, self.features_per_sound)
        
        # LSTM
        out, (h_n, c_n) = self.lstm(x)
        # Use last hidden state from both directions
        h_forward = h_n[-2]
        h_backward = h_n[-1]
        hidden = torch.cat([h_forward, h_backward], dim=1)
        
        return self.fc(hidden).squeeze(-1)


class TransformerModel(nn.Module):
    """Transformer treating each sound type as a token."""
    
    def __init__(self, input_size: int = 26, num_sounds: int = 1):
        super(TransformerModel, self).__init__()
        self.num_sounds = num_sounds
        self.features_per_sound = input_size // num_sounds
        
        self.embedding = nn.Linear(self.features_per_sound, 128)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=256,
            dropout=0.3,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
    
    def forward(self, x):
        batch_size = x.size(0)
        # Reshape: (batch, features) -> (batch, num_sounds, features_per_sound)
        x = x.view(batch_size, self.num_sounds, self.features_per_sound)
        
        # Embed and transform
        x = self.embedding(x)
        x = self.transformer(x)
        
        # Global average pooling
        x = x.mean(dim=1)
        
        return self.fc(x).squeeze(-1)


class CRNN(nn.Module):
    """CRNN: CNN + RNN hybrid model.
    First extracts local features with CNN, then captures temporal dependencies with LSTM.
    """
    
    def __init__(self, input_size: int = 26, num_sounds: int = 1):
        super(CRNN, self).__init__()
        self.num_sounds = num_sounds
        self.features_per_sound = input_size // num_sounds
        
        # CNN layers for local feature extraction
        self.conv = nn.Sequential(
            nn.Conv1d(num_sounds, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.3,
            bidirectional=True
        )
        
        # Attention layer
        self.attention = nn.Sequential(
            nn.Linear(128, 64),  # 64*2 for bidirectional
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
        # Classifier
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # Reshape: (batch, features) -> (batch, num_sounds, features_per_sound)
        x = x.view(batch_size, self.num_sounds, self.features_per_sound)
        
        # CNN: (batch, num_sounds, features) -> (batch, 128, features)
        x = self.conv(x)
        
        # Transpose for LSTM: (batch, 128, features) -> (batch, features, 128)
        x = x.permute(0, 2, 1)
        
        # LSTM: (batch, seq_len, 128)
        lstm_out, _ = self.lstm(x)
        
        # Attention mechanism
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        
        return self.fc(context).squeeze(-1)


def get_model(model_name: str, input_size: int, num_sounds: int):
    """Factory function to create models."""
    models = {
        'mlp': MLP(input_size),
        'wider_mlp': WiderMLP(input_size),
        'cnn1d': CNN1D(input_size, num_sounds),
        'lstm': LSTM(input_size, num_sounds),
        'transformer': TransformerModel(input_size, num_sounds),
        'crnn': CRNN(input_size, num_sounds)
    }
    
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    
    return models[model_name]


class FeaturesDataset(Dataset):
    """Dataset for cached features."""
    
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def train_model(X: np.ndarray, y: np.ndarray, model_name: str = 'mlp', num_sounds: int = 1, 
                epochs: int = 50, batch_size: int = 32, lr: float = 1e-3,
                X_external_test: np.ndarray = None, y_external_test: np.ndarray = None,
                external_test_name: str = None):
    """Train the model with the given features.
    
    Args:
        X, y: Training data
        model_name: Model architecture to use
        num_sounds: Number of sound types
        epochs: Training epochs
        batch_size: Batch size
        lr: Learning rate
        X_external_test, y_external_test: Optional external test set (e.g., Virufy)
        external_test_name: Name of external test set for display
    """
    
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
    
    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    # Create datasets
    train_dataset = FeaturesDataset(X_train, y_train)
    val_dataset = FeaturesDataset(X_val, y_val)
    test_dataset = FeaturesDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Model
    model = get_model(model_name, input_size=X.shape[1], num_sounds=num_sounds).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    # Training
    print(f"\n{'='*50}")
    print(f"Starting training ({epochs} epochs) - AdamW + GradClip")
    print(f"{'='*50}")
    
    best_val_auc = 0
    patience = 10
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0
        
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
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
            for features, labels in val_loader:
                features = features.to(device)
                outputs = model(features)
                probs = torch.sigmoid(outputs)
                val_probs.extend(probs.cpu().numpy())
                val_labels_list.extend(labels.numpy())
        
        val_preds = [1 if p > 0.5 else 0 for p in val_probs]
        val_acc = accuracy_score(val_labels_list, val_preds)
        val_f1 = f1_score(val_labels_list, val_preds, zero_division=0)
        val_auc = roc_auc_score(val_labels_list, val_probs) if len(set(val_labels_list)) > 1 else 0.0
        
        scheduler.step(val_auc)
        
        print(f"Epoch {epoch+1:2d}/{epochs} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | Val AUC: {val_auc:.4f}", end="")
        
        # Early stopping based on AUC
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
    
    # Final test
    print(f"\n{'='*50}")
    print("Final Test Evaluation")
    print(f"{'='*50}")
    
    model.eval()
    test_probs, test_labels_list = [], []
    
    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            outputs = model(features)
            probs = torch.sigmoid(outputs)
            test_probs.extend(probs.cpu().numpy())
            test_labels_list.extend(labels.numpy())
    
    test_preds = [1 if p > 0.5 else 0 for p in test_probs]
    
    # Calculate metrics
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
    
    # Confusion matrix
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
    
    # === EXTERNAL TEST SET EVALUATION (e.g., Virufy) ===
    if X_external_test is not None and y_external_test is not None:
        print(f"\n{'='*50}")
        print(f"External Test Evaluation: {external_test_name or 'External Dataset'}")
        print(f"{'='*50}")
        
        # Handle feature size mismatch
        # If external has fewer features (26 for Virufy vs 234 for all Coswara sounds),
        # we need to use only the first 26 features (cough features)
        if X_external_test.shape[1] != X.shape[1]:
            print(f"\nFeature size mismatch: Train={X.shape[1]}, External={X_external_test.shape[1]}")
            
            if X_external_test.shape[1] < X.shape[1]:
                # Train a simpler model for external testing with matching features
                print("Training a new model with matching feature size for external evaluation...")
                
                # Use only first sound's features from training data
                features_per_sound = 26
                X_train_reduced = X_train[:, :features_per_sound]
                X_val_reduced = X_val[:, :features_per_sound]
                
                # Re-scale
                scaler_ext = StandardScaler()
                X_train_reduced = scaler_ext.fit_transform(X_train_reduced)
                X_val_reduced = scaler_ext.transform(X_val_reduced)
                X_ext_scaled = scaler_ext.transform(X_external_test)
                
                # Train simple model
                model_ext = MLP(input_size=features_per_sound).to(device)
                criterion_ext = nn.BCEWithLogitsLoss()
                optimizer_ext = optim.AdamW(model_ext.parameters(), lr=lr, weight_decay=1e-4)
                
                train_ext_dataset = FeaturesDataset(X_train_reduced, y_train)
                train_ext_loader = DataLoader(train_ext_dataset, batch_size=batch_size, shuffle=True)
                
                # Quick training
                model_ext.train()
                for epoch in range(min(30, epochs)):
                    for features, labels in train_ext_loader:
                        features = features.to(device)
                        labels = labels.to(device)
                        optimizer_ext.zero_grad()
                        outputs = model_ext(features)
                        loss = criterion_ext(outputs, labels)
                        loss.backward()
                        optimizer_ext.step()
                
                model_ext.eval()
            else:
                # External has more features, use trained model
                X_ext_scaled = scaler.transform(X_external_test[:, :X.shape[1]])
                model_ext = model
        else:
            X_ext_scaled = scaler.transform(X_external_test)
            model_ext = model
        
        # Evaluate on external test set
        ext_dataset = FeaturesDataset(X_ext_scaled, y_external_test)
        ext_loader = DataLoader(ext_dataset, batch_size=batch_size, shuffle=False)
        
        model_ext.eval()
        ext_probs, ext_labels_list = [], []
        
        with torch.no_grad():
            for features, labels in ext_loader:
                features = features.to(device)
                outputs = model_ext(features)
                probs = torch.sigmoid(outputs)
                ext_probs.extend(probs.cpu().numpy())
                ext_labels_list.extend(labels.numpy())
        
        ext_preds = [1 if p > 0.5 else 0 for p in ext_probs]
        
        ext_acc = accuracy_score(ext_labels_list, ext_preds)
        ext_prec = precision_score(ext_labels_list, ext_preds, zero_division=0)
        ext_rec = recall_score(ext_labels_list, ext_preds, zero_division=0)
        ext_f1 = f1_score(ext_labels_list, ext_preds, zero_division=0)
        
        try:
            ext_auc = roc_auc_score(ext_labels_list, ext_probs)
        except:
            ext_auc = 0.5
        
        print(f"\n{external_test_name} Results:")
        print(f"  Samples:   {len(ext_labels_list)} (pos: {sum(ext_labels_list)}, neg: {len(ext_labels_list) - sum(ext_labels_list)})")
        print(f"  Accuracy:  {ext_acc:.4f}")
        print(f"  Precision: {ext_prec:.4f}")
        print(f"  Recall:    {ext_rec:.4f}")
        print(f"  F1 Score:  {ext_f1:.4f}")
        print(f"  ROC-AUC:   {ext_auc:.4f}")
        
        cm_ext = confusion_matrix(ext_labels_list, ext_preds)
        print(f"\nConfusion Matrix ({external_test_name}):")
        print(f"  TN: {cm_ext[0,0]:4d} | FP: {cm_ext[0,1]:4d}")
        print(f"  FN: {cm_ext[1,0]:4d} | TP: {cm_ext[1,1]:4d}")
        
        results['external_accuracy'] = ext_acc
        results['external_f1'] = ext_f1
        results['external_auc'] = ext_auc
    
    # Save model
    os.makedirs('checkpoints', exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler_mean': scaler.mean_,
        'scaler_scale': scaler.scale_,
        'input_size': X.shape[1]
    }, 'checkpoints/coswara_best.pt')
    print("\nModel saved to checkpoints/coswara_best.pt")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Train on COVID-19 cough datasets')
    parser.add_argument('--sounds', type=str, nargs='+', default=['cough-heavy'],
                        choices=SOUND_TYPES, help='Sound types to use from Coswara')
    parser.add_argument('--model', type=str, default='mlp',
                        choices=['mlp', 'wider_mlp', 'cnn1d', 'lstm', 'transformer', 'crnn'],
                        help='Model architecture to use')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--compare_all', action='store_true', help='Compare all models')
    parser.add_argument('--test_dataset', type=str, choices=['coswara', 'virufy', 'both'], default='coswara',
                        help='Dataset to use for testing (default: coswara, use virufy for cross-dataset eval)')
    parser.add_argument('--train_dataset', type=str, choices=['coswara', 'virufy'], default='coswara',
                        help='Dataset to use for training (default: coswara)')
    parser.add_argument('--use_clean', action='store_true',
                        help='Use preprocessed (cleaned) audio features instead of raw')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seed for reproducibility
    set_seed(args.seed)
    
    # Determine preprocessing mode
    if args.use_clean:
        preprocess_mode = "CLEAN"
    else:
        preprocess_mode = "RAW"
    
    print("="*60)
    print("COVID-19 Cough Classification")
    print("="*60)
    print(f"Training dataset: {args.train_dataset.upper()}")
    print(f"Test dataset: {args.test_dataset.upper()}")
    print(f"Sound types: {args.sounds}")
    print(f"Audio preprocessing: {preprocess_mode}")
    
    # Determine cache directories based on preprocessing mode
    if args.use_clean:
        coswara_cache = CACHE_DIR_COSWARA_CLEAN
        virufy_cache = CACHE_DIR_VIRUFY_CLEAN
    else:
        coswara_cache = CACHE_DIR_COSWARA
        virufy_cache = CACHE_DIR_VIRUFY
    
    # Load training data
    if args.train_dataset == 'coswara':
        X, y = load_cached_data(coswara_cache, args.sounds, dataset_name="coswara")
    else:
        X, y = load_cached_data(virufy_cache, ['cough'], dataset_name="virufy")
    
    num_sounds = len(args.sounds) if args.train_dataset == 'coswara' else 1
    
    # Load external test data if requested
    X_external, y_external = None, None
    external_name = None
    
    if args.test_dataset == 'virufy' or args.test_dataset == 'both':
        try:
            X_external, y_external = load_cached_data(virufy_cache, ['cough'], dataset_name="virufy")
            external_name = f"Virufy ({preprocess_mode.lower()})"
        except FileNotFoundError as e:
            print(f"\nWarning: Could not load Virufy data - {e}")
            print("Run: python setup.py --dataset virufy")
            if args.use_clean:
                print("For clean features: python preprocess_virufy.py --clean")
    
    if args.compare_all:
        # Compare all models
        models = ['mlp', 'wider_mlp', 'cnn1d', 'lstm', 'transformer', 'crnn']
        results = []
        
        for model_name in models:
            # Reset seed for each model for fair comparison
            set_seed(args.seed)
            
            print(f"\n{'='*60}")
            print(f"Training: {model_name.upper()}")
            print(f"{'='*60}")
            
            result = train_model(X, y, model_name=model_name, num_sounds=num_sounds,
                                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                                X_external_test=X_external, y_external_test=y_external,
                                external_test_name=external_name)
            results.append((model_name, result))
        
        # Summary
        print(f"\n{'='*60}")
        print("MODEL COMPARISON SUMMARY")
        print(f"{'='*60}")
        
        if X_external is not None:
            print(f"{'Model':<15} {'AUC':>8} {'F1':>8} {'Acc':>8} | {'Ext AUC':>8} {'Ext F1':>8}")
            print("-" * 70)
            for name, res in results:
                ext_auc = res.get('external_auc', 0)
                ext_f1 = res.get('external_f1', 0)
                print(f"{name:<15} {res['auc']:>8.4f} {res['f1']:>8.4f} {res['accuracy']:>8.4f} | {ext_auc:>8.4f} {ext_f1:>8.4f}")
        else:
            print(f"{'Model':<15} {'AUC':>8} {'F1':>8} {'Accuracy':>10}")
            print("-" * 45)
            for name, res in results:
                print(f"{name:<15} {res['auc']:>8.4f} {res['f1']:>8.4f} {res['accuracy']:>10.4f}")
    else:
        # Train single model
        train_model(X, y, model_name=args.model, num_sounds=num_sounds,
                   epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                   X_external_test=X_external, y_external_test=y_external,
                   external_test_name=external_name)


if __name__ == "__main__":
    main()
