"""
models/efficientnet.py
Fine-tuned EfficientNet-B0 for binary chest X-ray classification.

The original classifier head is replaced with Dropout(0.4) + Linear(binary).
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import EfficientNet_B0_Weights


class EfficientNetB0Classifier(nn.Module):
    """
    EfficientNet-B0 with ImageNet weights.
    Original classifier head replaced with dropout(0.4) + Linear(1).

    Input : (B, 3, 224, 224)
    Output: (B, 1)  — raw logit
    """

    def __init__(self, dropout: float = 0.4) -> None:
        super().__init__()

        backbone = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

        # Replace the classifier: original is nn.Sequential([Dropout, Linear(1280, 1000)])
        in_features = backbone.classifier[1].in_features  # 1280
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, 1),
        )

        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_efficientnet() -> EfficientNetB0Classifier:
    """Return an initialised EfficientNetB0Classifier model."""
    return EfficientNetB0Classifier()
