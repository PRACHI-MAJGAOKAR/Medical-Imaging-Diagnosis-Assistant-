"""
preprocess.py
OpenCV loading + albumentations augmentation pipeline.
"""

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGE_SIZE = 224

# ImageNet statistics
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def get_train_transforms() -> A.Compose:
    """Augmentation pipeline used during training."""
    return A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms() -> A.Compose:
    """Minimal pipeline for validation and test splits."""
    return A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def load_image_cv2(image_path: str) -> np.ndarray:
    """
    Load an image from *image_path* with OpenCV and convert to RGB.

    Parameters
    ----------
    image_path : str
        Absolute or relative path to the image file.

    Returns
    -------
    np.ndarray
        HxWxC uint8 array in RGB colour order.
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


def preprocess_single_image(image_path: str, split: str = "val") -> "torch.Tensor":
    """
    Load and preprocess a single image for inference.

    Parameters
    ----------
    image_path : str
        Path to the chest X-ray image.
    split : str
        One of 'train', 'val', or 'test'.  Controls which transform is used.

    Returns
    -------
    torch.Tensor
        Float tensor of shape (1, 3, 224, 224) ready for model inference.
    """
    img = load_image_cv2(image_path)
    transform = get_train_transforms() if split == "train" else get_val_transforms()
    augmented = transform(image=img)
    tensor = augmented["image"].unsqueeze(0)  # add batch dim
    return tensor
