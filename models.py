"""
COVID-19 Cough Classification - Deep Learning Models
Implements CNN, 1D-CNN, CRNN, and ResNet-50 architectures for cough audio classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class CNN1D(nn.Module):
    """
    1D Convolutional Neural Network for raw audio or 1D feature sequences.
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        input_length: int = 132300,  # 6s at 22050Hz
        num_classes: int = 1,
        dropout: float = 0.5
    ):
        super(CNN1D, self).__init__()
        
        self.conv_layers = nn.Sequential(
            # Block 1
            nn.Conv1d(input_channels, 64, kernel_size=80, stride=4, padding=38),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Dropout(0.2),
            
            # Block 2
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Dropout(0.2),
            
            # Block 3
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Dropout(0.2),
            
            # Block 4
            nn.Conv1d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
            # No sigmoid - using BCEWithLogitsLoss for better numerical stability
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        x = self.classifier(x)
        return x.squeeze(-1)


class CNN2D(nn.Module):
    """
    2D Convolutional Neural Network for spectrogram-based classification.
    Works with Mel-spectrograms or MFCC features.
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        num_classes: int = 1,
        dropout: float = 0.5
    ):
        super(CNN2D, self).__init__()
        
        self.conv_layers = nn.Sequential(
            # Block 1
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            
            # Block 5
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
            # No sigmoid - using BCEWithLogitsLoss for better numerical stability
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        x = self.classifier(x)
        return x.squeeze(-1)


class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network.
    Combines CNN for feature extraction with LSTM for temporal modeling.
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        num_classes: int = 1,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.5,
        bidirectional: bool = True
    ):
        super(CRNN, self).__init__()
        
        # CNN feature extractor
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Dropout2d(0.2),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Dropout2d(0.2),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),  # Only pool in frequency dimension
            nn.Dropout2d(0.2),
            
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Dropout2d(0.2),
        )
        
        # LSTM for temporal modeling
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # Calculate CNN output size dynamically
        self.lstm = nn.LSTM(
            input_size=256 * 8,  # Will be adjusted based on actual input
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Attention mechanism
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.attention = nn.Sequential(
            nn.Linear(lstm_output_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
            # No sigmoid - using BCEWithLogitsLoss for better numerical stability
        )
        
        self._init_lstm_size = False
        
    def _init_lstm(self, x: torch.Tensor):
        """Initialize LSTM input size based on actual CNN output."""
        with torch.no_grad():
            cnn_out = self.cnn(x)
            batch, channels, height, width = cnn_out.shape
            lstm_input_size = channels * height
            
            # Reinitialize LSTM with correct input size
            self.lstm = nn.LSTM(
                input_size=lstm_input_size,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                batch_first=True,
                dropout=0.5 if self.num_layers > 1 else 0,
                bidirectional=self.bidirectional
            ).to(x.device)
            
        self._init_lstm_size = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Initialize LSTM on first forward pass
        if not self._init_lstm_size:
            self._init_lstm(x)
        
        # CNN feature extraction
        cnn_out = self.cnn(x)  # (batch, channels, height, width)
        
        # Reshape for LSTM: (batch, time, features)
        batch, channels, height, width = cnn_out.shape
        cnn_out = cnn_out.permute(0, 3, 1, 2)  # (batch, width, channels, height)
        cnn_out = cnn_out.reshape(batch, width, channels * height)
        
        # LSTM
        lstm_out, _ = self.lstm(cnn_out)  # (batch, time, hidden*2)
        
        # Attention
        attention_weights = self.attention(lstm_out)  # (batch, time, 1)
        attention_weights = F.softmax(attention_weights, dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)  # (batch, hidden*2)
        
        # Classification
        output = self.classifier(context)
        return output.squeeze(-1)


class ResNet50COVID(nn.Module):
    """
    ResNet-50 Transfer Learning for COVID-19 detection from spectrograms.
    
    Uses ImageNet pretrained weights and adapts for:
    - Single channel (grayscale) spectrogram input
    - Binary classification (COVID-19 positive/negative)
    
    Based on literature showing ResNet-50 achieves 0.98 AUC on Coswara dataset.
    """
    
    def __init__(
        self,
        num_classes: int = 1,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.5
    ):
        super(ResNet50COVID, self).__init__()
        
        # Load pretrained ResNet-50
        if pretrained:
            weights = models.ResNet50_Weights.IMAGENET1K_V2
            self.resnet = models.resnet50(weights=weights)
        else:
            self.resnet = models.resnet50(weights=None)
        
        # Modify first conv layer for single channel input
        # Original: Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        # New: Conv2d(1, 64, kernel_size=7, stride=2, padding=3)
        original_conv = self.resnet.conv1
        self.resnet.conv1 = nn.Conv2d(
            1, 64, 
            kernel_size=7, 
            stride=2, 
            padding=3, 
            bias=False
        )
        
        # Initialize new conv layer with mean of original weights
        if pretrained:
            with torch.no_grad():
                # Average the RGB channels to get single channel weights
                self.resnet.conv1.weight = nn.Parameter(
                    original_conv.weight.mean(dim=1, keepdim=True)
                )
        
        # Freeze backbone layers if requested (for faster training)
        if freeze_backbone:
            for name, param in self.resnet.named_parameters():
                if 'fc' not in name and 'layer4' not in name:
                    param.requires_grad = False
        
        # Replace final fully connected layer
        in_features = self.resnet.fc.in_features  # 2048 for ResNet-50
        self.resnet.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
            # No sigmoid - using BCEWithLogitsLoss for better numerical stability
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, 1, height, width)
               For spectrograms: typically (batch, 1, 128, 259)
               
        Returns:
            Output tensor of shape (batch,) with probabilities
        """
        # ResNet expects minimum 224x224 input, we'll use adaptive pooling
        # which is already built into ResNet (avgpool before fc)
        x = self.resnet(x)
        return x.squeeze(-1)


def get_model(
    model_name: str,
    input_channels: int = 1,
    num_classes: int = 1,
    device: str = 'cuda',
    pretrained: bool = True
) -> nn.Module:
    """
    Factory function to get a model by name.
    
    Args:
        model_name: 'cnn1d', 'cnn2d', 'crnn', or 'resnet50'
        input_channels: Number of input channels
        num_classes: Number of output classes (1 for binary)
        device: Device to place model on
        pretrained: Whether to use pretrained weights (for resnet50)
        
    Returns:
        Model instance
    """
    # Handle ResNet separately due to different constructor
    if model_name == 'resnet50':
        model = ResNet50COVID(
            num_classes=num_classes, 
            pretrained=pretrained,
            freeze_backbone=True,  # Freeze early layers for better transfer learning
            dropout=0.5
        )
        model = model.to(device)
        return model
    
    model_dict = {
        'cnn1d': CNN1D,
        'cnn2d': CNN2D,
        'crnn': CRNN
    }
    
    if model_name not in model_dict:
        raise ValueError(f"Unknown model: {model_name}. Choose from: {list(model_dict.keys()) + ['resnet50']}")
    
    model = model_dict[model_name](input_channels=input_channels, num_classes=num_classes)
    model = model.to(device)
    
    return model


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test models
    print("Testing model architectures...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Test input shapes
    batch_size = 4
    
    # Test CNN2D with Mel-spectrogram input
    print("\n--- CNN2D ---")
    mel_input = torch.randn(batch_size, 1, 128, 259).to(device)  # (batch, channels, n_mels, time)
    cnn2d = get_model('cnn2d', device=device)
    output = cnn2d(mel_input)
    print(f"Input shape: {mel_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Parameters: {count_parameters(cnn2d):,}")
    
    # Test CRNN with Mel-spectrogram input
    print("\n--- CRNN ---")
    crnn = get_model('crnn', device=device)
    output = crnn(mel_input)
    print(f"Input shape: {mel_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Parameters: {count_parameters(crnn):,}")
    
    # Test CNN1D with raw audio input
    print("\n--- CNN1D ---")
    raw_input = torch.randn(batch_size, 1, 132300).to(device)  # 6s at 22050Hz
    cnn1d = get_model('cnn1d', device=device)
    output = cnn1d(raw_input)
    print(f"Input shape: {raw_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Parameters: {count_parameters(cnn1d):,}")
    
    print("\nAll model tests passed!")
