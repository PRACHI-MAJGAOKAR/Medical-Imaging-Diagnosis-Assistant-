"""
gradcam.py
Grad-CAM heatmap generation using pytorch-grad-cam.

Supports all three architectures:
  - custom_cnn    → conv4 (last ConvBlock)
  - resnet50      → backbone.layer4
  - efficientnet  → backbone.features[-1]
"""

import sys
from pathlib import Path
from typing import Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

sys.path.insert(0, str(Path(__file__).parent))

from models.custom_cnn import CustomCNN
from models.resnet50 import ResNet50Classifier
from models.efficientnet import EfficientNetB0Classifier


# ---------------------------------------------------------------------------
# Target layer resolver
# ---------------------------------------------------------------------------

def _get_target_layer(model: nn.Module) -> nn.Module:
    """
    Return the last convolutional layer to hook for Grad-CAM,
    chosen based on the model's architecture class.

    Parameters
    ----------
    model : nn.Module

    Returns
    -------
    nn.Module  — the target layer
    """
    if isinstance(model, CustomCNN):
        # Last conv block's inner Sequential contains Conv2d → BN → ReLU → Pool
        # We hook the ReLU (index 2) inside the final ConvBlock
        return model.conv4.block[2]

    elif isinstance(model, ResNet50Classifier):
        # Last residual group in the ResNet backbone
        return model.backbone.layer4[-1]

    elif isinstance(model, EfficientNetB0Classifier):
        # Last MBConv block inside the feature extractor
        return model.backbone.features[-1]

    else:
        raise ValueError(
            f"Unknown model type: {type(model).__name__}. "
            "Add a target-layer rule in gradcam._get_target_layer()."
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    original_image_rgb: np.ndarray,
    target_class: int = 1,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Generate a Grad-CAM heatmap and overlay it on *original_image_rgb*.

    Parameters
    ----------
    model : nn.Module
        Loaded model in eval mode.
    image_tensor : torch.Tensor
        Pre-processed image tensor of shape (1, 3, 224, 224).
    original_image_rgb : np.ndarray
        The original (un-normalised) image in RGB order, uint8, any spatial size.
        It will be resized to 224×224 for the overlay.
    target_class : int
        Class index for which to compute Grad-CAM (1 = Pneumonia).
    alpha : float
        Blend ratio for the heatmap overlay (0 = no heatmap, 1 = full heatmap).

    Returns
    -------
    np.ndarray
        Blended image (uint8, RGB) of shape (224, 224, 3).
    """
    model.eval()
    target_layer = _get_target_layer(model)

    # pytorch-grad-cam expects the model to return logits.
    # For BCEWithLogitsLoss we output a single logit; wrap with a sigmoid
    # shim so ClassifierOutputTarget can index into it safely.
    class _SigmoidWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            # Return shape (B, 2) so index 1 == Pneumonia probability
            logit = self.inner(x)          # (B, 1)
            prob  = torch.sigmoid(logit)   # (B, 1)
            return torch.cat([1 - prob, prob], dim=1)  # (B, 2)

    wrapped = _SigmoidWrapper(model)

    with GradCAM(model=wrapped, target_layers=[target_layer]) as cam:
        targets = [ClassifierOutputTarget(target_class)]
        grayscale_cam = cam(
            input_tensor=image_tensor,
            targets=targets,
        )[0]  # shape: (224, 224), float32 in [0, 1]

    # Resize original image to 224×224 and normalise to [0, 1] float
    original_resized = cv2.resize(original_image_rgb, (224, 224))
    original_float   = original_resized.astype(np.float32) / 255.0

    # Blend heatmap onto image
    blended = show_cam_on_image(
        original_float,
        grayscale_cam,
        use_rgb=True,
        image_weight=1.0 - alpha,
    )  # returns uint8 RGB

    return blended


def generate_gradcam_from_path(
    model: nn.Module,
    image_path: str,
    target_class: int = 1,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Convenience wrapper: load image from *image_path*, preprocess it,
    run Grad-CAM, and return the blended overlay.

    Parameters
    ----------
    model       : loaded nn.Module
    image_path  : path to the chest X-ray image
    target_class: Grad-CAM class index
    alpha       : heatmap overlay strength

    Returns
    -------
    np.ndarray  — uint8 RGB blended image (224, 224, 3)
    """
    sys.path.insert(0, str(Path(__file__).parent))
    from preprocess import load_image_cv2, get_val_transforms

    img = load_image_cv2(image_path)
    transform = get_val_transforms()
    tensor = transform(image=img)["image"].unsqueeze(0)  # (1, 3, 224, 224)

    return generate_gradcam(
        model=model,
        image_tensor=tensor,
        original_image_rgb=img,
        target_class=target_class,
        alpha=alpha,
    )
