"""
COVID-19 Detection using Coswara Dataset
Fast training using pre-extracted audio features.

Usage:
    python preprocess.py              # Extract features (run once)
    python train.py --sounds cough-heavy --epochs 50
    python train.py --sounds cough-heavy breathing-deep --model mlp
    python train.py --compare_all     # Compare all models
"""

import os
import argparse
import numpy as np
from pathlib import Path
from typing import List, Tuple
from tqdm import tqdm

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

# Parameters
CACHE_DIR = Path("cached_features/coswara")

# Available sound types
SOUND_TYPES = [
    'cough-heavy', 'cough-shallow', 
    'breathing-deep', 'breathing-shallow',
    'vowel-a', 'vowel-e', 'vowel-o',
    'counting-normal', 'counting-fast'
]


def load_cached_data(cache_dir: Path = CACHE_DIR, sound_types: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Load cached features for specified sound types."""
    
    if sound_types is None:
        sound_types = ['cough-heavy']
    
    # Load index
    index_path = cache_dir / '_index.npz'
    if not index_path.exists():
        raise FileNotFoundError("Cache not found! Run: python preprocess_coswara.py")
    
    index = np.load(index_path, allow_pickle=True)
    user_ids = index['user_ids']
    labels = index['labels']
    available_sounds = index['available_sounds']
    
    print(f"Loaded index: {len(user_ids)} users")
    print(f"Requested sounds: {sound_types}")
    
    # Filter users who have all requested sound types
    features_list = []
    labels_list = []
    
    for i, user_id in enumerate(tqdm(user_ids, desc="Loading features")):
        user_sounds = set(available_sounds[i])
        
        # Check if all requested sounds are available
        if not all(s in user_sounds for s in sound_types):
            continue
        
        # Load features
        cache_file = cache_dir / f"{user_id}.npz"
        data = np.load(cache_file)
        
        # Concatenate features from all sound types
        user_features = []
        for sound in sound_types:
            user_features.append(data[sound])
        
        combined = np.concatenate(user_features)
        features_list.append(combined)
        labels_list.append(labels[i])
    
    X = np.array(features_list)
    y = np.array(labels_list)
    
    print(f"\nLoaded {len(X)} samples")
    print(f"  Feature size: {X.shape[1]} ({len(sound_types)} x 26)")
    print(f"  Positive: {y.sum()}")
    print(f"  Negative: {len(y) - y.sum()}")
    
    return X, y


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
                epochs: int = 50, batch_size: int = 32, lr: float = 1e-3):
    """Train the model with the given features."""
    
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
    
    # Save model
    os.makedirs('checkpoints', exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler_mean': scaler.mean_,
        'scaler_scale': scaler.scale_,
        'input_size': X.shape[1]
    }, 'checkpoints/coswara_best.pt')
    print("\nModel saved to checkpoints/coswara_best.pt")
    
    # Return results for comparison
    return {
        'accuracy': test_acc,
        'precision': test_prec,
        'recall': test_rec,
        'f1': test_f1,
        'auc': test_auc
    }


def main():
    parser = argparse.ArgumentParser(description='Train on Coswara cached features')
    parser.add_argument('--sounds', type=str, nargs='+', default=['cough-heavy'],
                        choices=SOUND_TYPES, help='Sound types to use')
    parser.add_argument('--model', type=str, default='mlp',
                        choices=['mlp', 'wider_mlp', 'cnn1d', 'lstm', 'transformer', 'crnn'],
                        help='Model architecture to use')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--compare_all', action='store_true', help='Compare all models')
    
    args = parser.parse_args()
    
    print(f"Sound types: {args.sounds}")
    
    # Load cached data
    X, y = load_cached_data(CACHE_DIR, args.sounds)
    num_sounds = len(args.sounds)
    
    if args.compare_all:
        # Compare all models
        models = ['mlp', 'wider_mlp', 'cnn1d', 'lstm', 'transformer', 'crnn']
        results = []
        
        for model_name in models:
            print(f"\n{'='*60}")
            print(f"Training: {model_name.upper()}")
            print(f"{'='*60}")
            
            result = train_model(X, y, model_name=model_name, num_sounds=num_sounds,
                                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
            results.append((model_name, result))
        
        # Summary
        print(f"\n{'='*60}")
        print("MODEL COMPARISON SUMMARY")
        print(f"{'='*60}")
        print(f"{'Model':<15} {'AUC':>8} {'F1':>8} {'Accuracy':>10}")
        print("-" * 45)
        for name, res in results:
            print(f"{name:<15} {res['auc']:>8.4f} {res['f1']:>8.4f} {res['accuracy']:>10.4f}")
    else:
        # Train single model
        train_model(X, y, model_name=args.model, num_sounds=num_sounds,
                   epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
