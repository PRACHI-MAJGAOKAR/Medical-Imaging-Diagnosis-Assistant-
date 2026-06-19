"""
models/custom_cnn.py
4-block CNN built from scratch for binary chest X-ray classification.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv2d → BatchNorm2d → ReLU → MaxPool2d."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomCNN(nn.Module):
    """
    Custom CNN with 4 convolutional blocks, global average pooling,
    two fully-connected layers, dropout 0.5, and a binary output.

    Input : (B, 3, 224, 224)
    Output: (B, 1)  — raw logit (use with BCEWithLogitsLoss)
    """

    def __init__(self, dropout: float = 0.5) -> None:
        super().__init__()

        # Four convolutional blocks
        # 224 → 112 → 56 → 28 → 14  (spatial after each MaxPool)
        self.conv1 = ConvBlock(3, 32)
        self.conv2 = ConvBlock(32, 64)
        self.conv3 = ConvBlock(64, 128)
        self.conv4 = ConvBlock(128, 256)   # last conv block — used for Grad-CAM

        # Global average pooling: (B, 256, 14, 14) → (B, 256)
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.global_avg_pool(x)
        x = self.classifier(x)
        return x


def build_custom_cnn(dropout: float = 0.5) -> CustomCNN:
    """Return an initialised CustomCNN model."""
    return CustomCNN(dropout=dropout)
