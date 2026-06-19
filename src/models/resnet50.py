"""
models/resnet50.py
Fine-tuned ResNet-50 for binary chest X-ray classification.

Frozen: layers 1, 2, and 3 (first three residual groups).
Trainable: layer4 (last residual block) + fc head.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights


class ResNet50Classifier(nn.Module):
    """
    ResNet-50 with ImageNet weights.
    All layers frozen except the last two residual blocks (layer3, layer4)
    and the final FC head which is replaced by a binary classifier.

    Input : (B, 3, 224, 224)
    Output: (B, 1)  — raw logit
    """

    def __init__(self) -> None:
        super().__init__()

        backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)

        # Freeze everything
        for param in backbone.parameters():
            param.requires_grad = False

        # Unfreeze layer3, layer4, and the final average pool
        for param in backbone.layer3.parameters():
            param.requires_grad = True
        for param in backbone.layer4.parameters():
            param.requires_grad = True

        # Replace the default classifier (1000-class) with a binary head
        in_features = backbone.fc.in_features  # 2048 for ResNet-50
        backbone.fc = nn.Linear(in_features, 1)

        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_resnet50() -> ResNet50Classifier:
    """Return an initialised ResNet50Classifier model."""
    return ResNet50Classifier()
