"""
COVID-19 Detection using Coswara Dataset
Uses cough sounds with PCR-verified labels for reliable training.
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Optional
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
SAMPLE_RATE = 22050
DURATION = 5.0
COSWARA_DIR = Path("Coswara-Data")


def get_label(covid_status: str) -> Optional[int]:
    """
    Convert covid_status to binary label.
    
    Returns:
        1 = COVID positive (mild, moderate, asymp)
        0 = Healthy
        None = Exclude (recovered, exposed, under validation)
    """
    positive_statuses = ['positive_mild', 'positive_moderate', 'positive_asymp']
    negative_statuses = ['healthy']
    
    if covid_status in positive_statuses:
        return 1
    elif covid_status in negative_statuses:
        return 0
    else:
        return None  # Exclude ambiguous cases


def extract_summary_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extract 26 summary features from audio (like Klangio/CovidCoughNet).
    """
    # Spectral features
    chroma_stft = np.mean(librosa.feature.chroma_stft(y=y, sr=sr))
    rmse = np.mean(librosa.feature.rms(y=y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    
    # MFCCs (20 coefficients)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(c) for c in mfcc]
    
    # Combine all features
    features = [chroma_stft, rmse, spectral_centroid, spectral_bandwidth, rolloff, zcr] + mfcc_means
    return np.array(features, dtype=np.float32)


def load_coswara_data(data_dir: Path = COSWARA_DIR, sound_types: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load Coswara dataset and extract features.
    
    Args:
        data_dir: Path to Coswara-Data folder
        sound_types: List of sound types to combine (e.g., ['cough-heavy', 'cough-shallow'])
    """
    if sound_types is None:
        sound_types = ['cough-heavy']
    
    # Load metadata
    metadata_path = data_dir / 'combined_data.csv'
    df = pd.read_csv(metadata_path)
    print(f"Loaded metadata: {len(df)} records")
    
    # Add binary label
    df['label'] = df['covid_status'].apply(get_label)
    
    # Filter out None labels
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)
    print(f"After filtering: {len(df)} records")
    print(f"  Positive: {df['label'].sum()}")
    print(f"  Negative: {len(df) - df['label'].sum()}")
    
    # Build user folder cache (user_id -> folder path)
    extracted_dir = data_dir / 'Extracted_data'
    user_folders = {}
    for date_folder in extracted_dir.iterdir():
        if date_folder.is_dir():
            for user_folder in date_folder.iterdir():
                if user_folder.is_dir():
                    user_folders[user_folder.name] = user_folder
    print(f"Found {len(user_folders)} user folders")
    
    # Extract features
    features_list = []
    labels_list = []
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {'+'.join(sound_types)}"):
        user_id = row['id']
        label = row['label']
        
        user_folder = user_folders.get(user_id)
        if user_folder is None:
            continue
        
        # Collect features from all sound types
        user_features = []
        valid = True
        
        for sound_type in sound_types:
            audio_path = user_folder / f"{sound_type}.wav"
            if not audio_path.exists():
                valid = False
                break
            
            try:
                y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
                
                if len(y) < sr:  # Skip very short audio
                    valid = False
                    break
                
                features = extract_summary_features(y, sr)
                user_features.append(features)
            except Exception as e:
                valid = False
                break
        
        if valid and len(user_features) == len(sound_types):
            # Concatenate features from all sound types
            combined = np.concatenate(user_features)
            features_list.append(combined)
            labels_list.append(label)
    
    X = np.array(features_list)
    y = np.array(labels_list)
    
    print(f"\nExtracted {len(X)} samples")
    print(f"  Feature size: {X.shape[1]} ({len(sound_types)} x 26)")
    print(f"  Positive: {y.sum()}")
    print(f"  Negative: {len(y) - y.sum()}")
    
    return X, y


class CoughNet(nn.Module):
    """Simple DNN for cough classification."""
    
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


class AudioDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def train_model(X: np.ndarray, y: np.ndarray, epochs: int = 50, batch_size: int = 32, lr: float = 1e-3):
    """Train the model with proper class balancing."""
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
    
    print(f"\nData split:")
    print(f"  Train: {len(X_train)} (pos: {int(y_train.sum())}, neg: {int(len(y_train) - y_train.sum())})")
    print(f"  Val:   {len(X_val)} (pos: {int(y_val.sum())}, neg: {int(len(y_val) - y_val.sum())})")
    print(f"  Test:  {len(X_test)} (pos: {int(y_test.sum())}, neg: {int(len(y_test) - y_test.sum())})")
    
    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    # Calculate class weight
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    print(f"\nClass weight: {pos_weight:.2f}")
    
    # Create datasets
    train_dataset = AudioDataset(X_train, y_train)
    val_dataset = AudioDataset(X_val, y_val)
    test_dataset = AudioDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Model
    model = CoughNet(input_size=X.shape[1]).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    # Training loop
    print(f"\n{'='*50}")
    print(f"Starting training ({epochs} epochs)")
    print(f"{'='*50}")
    
    best_val_auc = 0
    patience = 15
    patience_counter = 0
    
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
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validate
        model.eval()
        val_preds, val_probs, val_labels = [], [], []
        
        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(device)
                outputs = model(features)
                probs = torch.sigmoid(outputs)
                val_probs.extend(probs.cpu().numpy())
                val_preds.extend((probs > 0.5).float().cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, zero_division=0)
        val_auc = roc_auc_score(val_labels, val_probs) if len(set(val_labels)) > 1 else 0.0
        
        scheduler.step(val_auc)
        
        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | Val AUC: {val_auc:.4f}")
        
        # Early stopping based on AUC
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            os.makedirs('checkpoints', exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'scaler': scaler,
                'val_auc': val_auc
            }, 'checkpoints/coswara_best.pt')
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
    
    checkpoint = torch.load('checkpoints/coswara_best.pt', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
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
    
    test_acc = accuracy_score(test_labels, test_preds)
    test_prec = precision_score(test_labels, test_preds, zero_division=0)
    test_rec = recall_score(test_labels, test_preds, zero_division=0)
    test_f1 = f1_score(test_labels, test_preds, zero_division=0)
    test_auc = roc_auc_score(test_labels, test_probs)
    
    print(f"\nTest Results:")
    print(f"  Accuracy:  {test_acc:.4f}")
    print(f"  Precision: {test_prec:.4f}")
    print(f"  Recall:    {test_rec:.4f}")
    print(f"  F1 Score:  {test_f1:.4f}")
    print(f"  ROC-AUC:   {test_auc:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(test_labels, test_preds)
    print(f"\nConfusion Matrix:")
    print(f"  TN: {cm[0,0]:4d} | FP: {cm[0,1]:4d}")
    print(f"  FN: {cm[1,0]:4d} | TP: {cm[1,1]:4d}")
    
    # Save results
    results = {
        'test_accuracy': test_acc,
        'test_precision': test_prec,
        'test_recall': test_rec,
        'test_f1': test_f1,
        'test_auc': test_auc,
        'best_val_auc': best_val_auc,
        'confusion_matrix': cm.tolist()
    }
    
    os.makedirs('results', exist_ok=True)
    with open('results/coswara_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    return model, scaler


def main():
    parser = argparse.ArgumentParser(description='Train COVID-19 detector on Coswara dataset')
    parser.add_argument('--sounds', type=str, default='cough-heavy,cough-shallow',
                        help='Comma-separated sound types (cough-heavy, cough-shallow, breathing-deep, etc.)')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    
    args = parser.parse_args()
    sound_types = [s.strip() for s in args.sounds.split(',')]
    
    print("="*50)
    print("COVID-19 Detection using Coswara Dataset")
    print("="*50)
    print(f"Sound types: {sound_types}")
    
    # Load data
    X, y = load_coswara_data(COSWARA_DIR, sound_types=sound_types)
    
    if len(X) == 0:
        print("No data found! Make sure Coswara data is extracted.")
        return
    
    # Train
    model, scaler = train_model(X, y, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
