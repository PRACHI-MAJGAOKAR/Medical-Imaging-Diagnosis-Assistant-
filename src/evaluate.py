"""
evaluate.py
Evaluate a saved model checkpoint on the test set.

Usage:
    python evaluate.py --checkpoint checkpoints/resnet50_best.pth \
                       --data_dir data/chest_xray
"""

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).parent))

from dataset import build_dataloaders
from models import MODEL_REGISTRY


# ---------------------------------------------------------------------------
# Core evaluation function
# ---------------------------------------------------------------------------

def evaluate(
    model: nn.Module,
    data_dir: str = "data/chest_xray",
    batch_size: int = 32,
    num_workers: int = 4,
    device: torch.device = None,
) -> Dict[str, float]:
    """
    Run the model on the *test* split and return a dict of metrics.

    Parameters
    ----------
    model      : a loaded PyTorch model in eval mode
    data_dir   : root directory of the chest_xray dataset
    batch_size : DataLoader batch size
    num_workers: DataLoader workers
    device     : torch device; if None, auto-selected

    Returns
    -------
    dict with keys: accuracy, auc, precision, recall, f1
    Also prints the confusion matrix.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader = build_dataloaders(
        root_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    model.to(device).eval()

    all_labels: list[int] = []
    all_preds:  list[int] = []
    all_probs:  list[float] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images).squeeze(1)
            probs  = torch.sigmoid(logits).cpu().numpy()
            preds  = (probs >= 0.5).astype(int)

            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    accuracy  = accuracy_score(all_labels, all_preds)
    auc_score = roc_auc_score(all_labels, all_probs)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall    = recall_score(all_labels, all_preds, zero_division=0)
    f1        = f1_score(all_labels, all_preds, zero_division=0)
    cm        = confusion_matrix(all_labels, all_preds)

    print("=" * 50)
    print("Test Set Evaluation Results")
    print("=" * 50)
    print(f"  Accuracy  : {accuracy:.4f}")
    print(f"  AUC       : {auc_score:.4f}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print(f"  Labels    : [NORMAL, PNEUMONIA]")
    print(f"  {cm}")
    print("=" * 50)

    return {
        "accuracy":  accuracy,
        "auc":       auc_score,
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
    }


# ---------------------------------------------------------------------------
# Checkpoint loader
# ---------------------------------------------------------------------------

def load_model_from_checkpoint(checkpoint_path: str) -> nn.Module:
    """
    Load a PyTorch model from a checkpoint saved by train.py.

    Parameters
    ----------
    checkpoint_path : str
        Path to the .pth checkpoint file.

    Returns
    -------
    nn.Module  (in eval mode, on CPU)
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model_name = ckpt["model_name"]

    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unrecognised model name in checkpoint: {model_name}")

    model = MODEL_REGISTRY[model_name]()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a chest X-ray classifier.")
    parser.add_argument(
        "--checkpoint", required=True,
        help="Path to the .pth checkpoint file.",
    )
    parser.add_argument("--data_dir",    default="data/chest_xray")
    parser.add_argument("--batch_size",  type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = load_model_from_checkpoint(args.checkpoint)
    metrics = evaluate(
        model=model,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
