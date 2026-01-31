"""
COVID-19 Cough Classification - MLP Training with Summary Features
Based on Klangio's approach: Extract summary statistics from audio and train simple DNN.
"""

import os
import argparse
import json
import numpy as np
import librosa
from pathlib import Path
from datetime import datetime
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

from data_loader import load_metadata, create_binary_labels, load_audio

# Parameters
SAMPLE_RATE = 22050
DURATION = 5.0  # seconds


def extract_summary_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    """
    Extract summary statistics from audio (Klangio approach).
    Returns 26 features: chroma, rmse, spectral features, and 20 MFCCs.
    """
    # Spectral features
    chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr)
    rmse = librosa.feature.rms(y=y)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    
    # Create feature dict with mean values
    features = {
        'chroma_stft': np.mean(chroma_stft),
        'rmse': np.mean(rmse),
        'spectral_centroid': np.mean(spectral_centroid),
        'spectral_bandwidth': np.mean(spectral_bandwidth),
        'rolloff': np.mean(rolloff),
        'zero_crossing_rate': np.mean(zcr),
    }
    
    # Add 20 MFCCs
    for i, c in enumerate(mfcc):
        features[f'mfcc{i+1}'] = np.mean(c)
    
    return features


class CoughNet(nn.Module):
    """Simple DNN for cough classification (Klangio architecture)."""
    
    def __init__(self, input_size: int = 26):
        super(CoughNet, self).__init__()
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


class SummaryFeaturesDataset(Dataset):
    """Dataset for summary features."""
    
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def prepare_data(data_dir: Path, limit: int = None, balance_ratio: float = 3.0):
    """Load audio files and extract summary features."""
    
    # Load metadata
    print("Loading metadata...")
    df = load_metadata(data_dir, limit=limit)
    df = create_binary_labels(df)
    
    # Separate by class
    pos_df = df[df['label'] == 1]
    neg_df = df[df['label'] == 0]
    
    print(f"\nOriginal: {len(neg_df)} negative, {len(pos_df)} positive")
    
    # Undersample negatives
    n_pos = len(pos_df)
    max_neg = int(n_pos * balance_ratio)
    if len(neg_df) > max_neg:
        neg_df = neg_df.sample(n=max_neg, random_state=42)
        print(f"Undersampled: {max_neg} negative, {n_pos} positive")
    
    # Combine
    df = pd.concat([pos_df, neg_df]).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Final dataset: {len(df)} samples")
    
    # Extract features
    print("\nExtracting summary features...")
    all_features = []
    all_labels = []
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing audio"):
        try:
            # Load audio
            y, sr = librosa.load(row['audio_path'], sr=SAMPLE_RATE, duration=DURATION, mono=True)
            
            if len(y) < sr:  # Skip very short audio
                continue
            
            # Extract features
            feat_dict = extract_summary_features(y, sr)
            feat_vector = list(feat_dict.values())
            
            all_features.append(feat_vector)
            all_labels.append(row['label'])
            
        except Exception as e:
            continue
    
    X = np.array(all_features, dtype=np.float32)
    y = np.array(all_labels, dtype=np.float32)
    
    print(f"\nExtracted features from {len(X)} samples")
    print(f"  Feature shape: {X.shape}")
    print(f"  Positive: {int(y.sum())}, Negative: {int(len(y) - y.sum())}")
    
    return X, y


def train_model(X: np.ndarray, y: np.ndarray, epochs: int = 30, batch_size: int = 32, lr: float = 1e-3):
    """Train the MLP model."""
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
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
    
    print(f"\nFeature scaling applied")
    print(f"  Mean range: [{X_train.mean(axis=0).min():.2f}, {X_train.mean(axis=0).max():.2f}]")
    print(f"  Std range: [{X_train.std(axis=0).min():.2f}, {X_train.std(axis=0).max():.2f}]")
    
    # Create datasets
    train_dataset = SummaryFeaturesDataset(X_train, y_train)
    val_dataset = SummaryFeaturesDataset(X_val, y_val)
    test_dataset = SummaryFeaturesDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Model
    model = CoughNet(input_size=X.shape[1]).to(device)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training loop
    print(f"\n{'='*50}")
    print(f"Starting training ({epochs} epochs)")
    print(f"{'='*50}")
    
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0
        train_preds, train_labels = [], []
        
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            probs = torch.sigmoid(outputs)
            train_preds.extend((probs > 0.5).float().cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
        
        train_loss /= len(train_loader)
        train_acc = accuracy_score(train_labels, train_preds)
        
        # Validate
        model.eval()
        val_loss = 0
        val_preds, val_probs, val_labels = [], [], []
        
        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(device)
                labels = labels.to(device)
                
                outputs = model(features)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                probs = torch.sigmoid(outputs)
                val_probs.extend(probs.cpu().numpy())
                val_preds.extend((probs > 0.5).float().cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, zero_division=0)
        val_auc = roc_auc_score(val_labels, val_probs) if len(set(val_labels)) > 1 else 0.0
        
        scheduler.step(val_loss)
        
        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        print(f"  Val F1: {val_f1:.4f} | Val AUC: {val_auc:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'checkpoints/mlp_best.pt')
            print("  [Best model saved]")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    # Final test
    print(f"\n{'='*50}")
    print("Final Test Evaluation")
    print(f"{'='*50}")
    
    model.load_state_dict(torch.load('checkpoints/mlp_best.pt', weights_only=True))
    model.eval()
    
    test_preds, test_probs, test_labels = [], [], []
    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            outputs = model(features)
            probs = torch.sigmoid(outputs)
            test_probs.extend(probs.cpu().numpy())
            test_preds.extend((probs > 0.5).float().cpu().numpy())
            test_labels.extend(labels.cpu().numpy())
    
    print(f"\nTest Results:")
    print(f"  Accuracy:  {accuracy_score(test_labels, test_preds):.4f}")
    print(f"  Precision: {precision_score(test_labels, test_preds, zero_division=0):.4f}")
    print(f"  Recall:    {recall_score(test_labels, test_preds, zero_division=0):.4f}")
    print(f"  F1 Score:  {f1_score(test_labels, test_preds, zero_division=0):.4f}")
    print(f"  ROC-AUC:   {roc_auc_score(test_labels, test_probs):.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(test_labels, test_preds)
    print(f"\nConfusion Matrix:")
    print(f"  TN: {cm[0,0]:4d} | FP: {cm[0,1]:4d}")
    print(f"  FN: {cm[1,0]:4d} | TP: {cm[1,1]:4d}")
    
    return model, scaler


def main():
    import pandas as pd  # Import here to avoid circular
    
    parser = argparse.ArgumentParser(description='MLP Training with Summary Features')
    parser.add_argument('--data_dir', type=str, default='coughvid_20211012')
    parser.add_argument('--limit', type=int, default=None, help='Limit number of samples')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--balance_ratio', type=float, default=3.0, help='Neg:Pos ratio')
    
    args = parser.parse_args()
    
    # Ensure checkpoint dir exists
    os.makedirs('checkpoints', exist_ok=True)
    
    # Prepare data
    X, y = prepare_data(Path(args.data_dir), limit=args.limit, balance_ratio=args.balance_ratio)
    
    # Train
    model, scaler = train_model(X, y, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    
    print("\nTraining complete!")


if __name__ == "__main__":
    # Need pandas for prepare_data
    import pandas as pd
    main()
