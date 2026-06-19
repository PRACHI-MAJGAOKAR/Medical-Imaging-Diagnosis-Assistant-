"""Models package."""
from models.custom_cnn import build_custom_cnn
from models.resnet50 import build_resnet50
from models.efficientnet import build_efficientnet

MODEL_REGISTRY = {
    "custom_cnn": build_custom_cnn,
    "resnet50": build_resnet50,
    "efficientnet": build_efficientnet,
}

__all__ = ["MODEL_REGISTRY", "build_custom_cnn", "build_resnet50", "build_efficientnet"]
