"""
dataset.py
PyTorch Dataset for the Kaggle Chest X-Ray Pneumonia dataset.

Folder structure expected:
    data/chest_xray/
        train/
            NORMAL/
            PNEUMONIA/
        val/
            NORMAL/
            PNEUMONIA/
        test/
            NORMAL/
            PNEUMONIA/
"""

import os
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from preprocess import get_train_transforms, get_val_transforms, load_image_cv2

# Class mapping
CLASS_TO_IDX = {"NORMAL": 0, "PNEUMONIA": 1}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}


class ChestXRayDataset(Dataset):
    """
    PyTorch Dataset for binary chest X-ray classification.

    Parameters
    ----------
    root_dir : str
        Path to the base data directory (e.g. 'data/chest_xray').
    split : str
        One of 'train', 'val', or 'test'.
    transform : optional albumentations Compose
        Override the default transform for this split.
    """

    def __init__(
        self,
        root_dir: str,
        split: str,
        transform=None,
    ) -> None:
        assert split in ("train", "val", "test"), f"Unknown split: {split}"
        self.split = split
        self.root_dir = Path(root_dir) / split

        if transform is not None:
            self.transform = transform
        elif split == "train":
            self.transform = get_train_transforms()
        else:
            self.transform = get_val_transforms()

        self.samples: list[Tuple[Path, int]] = []
        self._load_samples()

    def _load_samples(self) -> None:
        """Walk the class sub-directories and collect (path, label) pairs."""
        valid_exts = {".jpg", ".jpeg", ".png"}
        for class_name, label in CLASS_TO_IDX.items():
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                raise FileNotFoundError(
                    f"Expected class directory not found: {class_dir}"
                )
            for fname in sorted(class_dir.iterdir()):
                if fname.suffix.lower() in valid_exts:
                    self.samples.append((fname, label))

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        img = load_image_cv2(str(img_path))
        augmented = self.transform(image=img)
        image_tensor = augmented["image"]  # shape: (3, 224, 224) float32
        return image_tensor, label


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def build_dataloaders(
    root_dir: str = "data/chest_xray",
    batch_size: int = 32,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Return (train_loader, val_loader, test_loader).

    Parameters
    ----------
    root_dir : str
        Base directory containing train/val/test sub-folders.
    batch_size : int
        Samples per mini-batch.
    num_workers : int
        Dataloader worker processes.

    Returns
    -------
    Tuple[DataLoader, DataLoader, DataLoader]
    """
    train_ds = ChestXRayDataset(root_dir, "train")
    val_ds   = ChestXRayDataset(root_dir, "val")
    test_ds  = ChestXRayDataset(root_dir, "test")

    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    return train_loader, val_loader, test_loader
