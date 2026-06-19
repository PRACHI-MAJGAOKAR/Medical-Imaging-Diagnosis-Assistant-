"""
train.py
Training loop for all three model architectures with MLflow experiment tracking.

Usage:
    python train.py --model resnet50 --epochs 20 --lr 1e-4 --batch_size 32
    python train.py --model efficientnet --epochs 20 --lr 1e-4 --batch_size 32
    python train.py --model custom_cnn --epochs 30 --lr 1e-3 --batch_size 32
"""

import argparse
import os
import sys
import time
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

# Make src/ importable when running directly
sys.path.insert(0, str(Path(__file__).parent))

from dataset import build_dataloaders
from models import MODEL_REGISTRY


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def compute_auc(model: nn.Module, loader, device: torch.device) -> float:
    """Return the ROC-AUC score over *loader* using *model*."""
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.numpy().tolist())
    return roc_auc_score(all_labels, all_probs)


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer,
    device: torch.device,
    train: bool,
) -> float:
    """Run one epoch; return mean loss."""
    model.train(train)
    total_loss = 0.0
    n_batches = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device)
            labels = labels.float().to(device)

            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1
    return total_loss / n_batches


# ---------------------------------------------------------------------------
# Main training entry-point
# ---------------------------------------------------------------------------

def train(
    model_name: str,
    epochs: int,
    lr: float,
    batch_size: int,
    data_dir: str = "data/chest_xray",
    num_workers: int = 4,
    checkpoint_dir: str = "checkpoints",
    mlflow_tracking_uri: str = "mlruns",
) -> None:
    """
    Full training loop for the selected architecture.

    Parameters
    ----------
    model_name   : one of 'custom_cnn', 'resnet50', 'efficientnet'
    epochs       : number of training epochs
    lr           : initial learning rate
    batch_size   : mini-batch size
    data_dir     : root directory of the chest_xray dataset
    num_workers  : DataLoader workers
    checkpoint_dir: where to save the best model checkpoint
    mlflow_tracking_uri: URI for the MLflow tracking server
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    train_loader, val_loader, _ = build_dataloaders(
        root_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Choose from: {list(MODEL_REGISTRY.keys())}"
        )
    model = MODEL_REGISTRY[model_name]().to(device)

    # ------------------------------------------------------------------
    # Loss, optimiser, scheduler
    # ------------------------------------------------------------------
    criterion = nn.BCEWithLogitsLoss()
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)

    # ------------------------------------------------------------------
    # MLflow run
    # ------------------------------------------------------------------
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment("ChestXRay-Pneumonia")

    with mlflow.start_run(run_name=f"{model_name}_{int(time.time())}"):
        # Log hyper-parameters
        mlflow.log_params({
            "model": model_name,
            "epochs": epochs,
            "lr": lr,
            "batch_size": batch_size,
        })

        best_auc = 0.0
        best_ckpt_path = Path(checkpoint_dir) / f"{model_name}_best.pth"

        for epoch in range(1, epochs + 1):
            train_loss = run_epoch(
                model, train_loader, criterion, optimizer, device, train=True
            )
            val_loss = run_epoch(
                model, val_loader, criterion, optimizer, device, train=False
            )

            # Accuracy on val set
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    labels = labels.to(device)
                    preds = (torch.sigmoid(model(images).squeeze(1)) >= 0.5).long()
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
            val_accuracy = correct / total
            val_auc = compute_auc(model, val_loader, device)

            scheduler.step(val_auc)

            # Log metrics
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                    "val_auc": val_auc,
                },
                step=epoch,
            )

            print(
                f"Epoch {epoch:3d}/{epochs}  "
                f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                f"val_acc={val_accuracy:.4f}  val_auc={val_auc:.4f}"
            )

            # Save best checkpoint
            if val_auc > best_auc:
                best_auc = val_auc
                torch.save(
                    {
                        "epoch": epoch,
                        "model_name": model_name,
                        "model_state_dict": model.state_dict(),
                        "val_auc": val_auc,
                        "val_accuracy": val_accuracy,
                    },
                    best_ckpt_path,
                )
                print(f"  ✓ Best model saved (val_auc={best_auc:.4f})")

        # Log the best checkpoint as an MLflow artifact
        mlflow.log_artifact(str(best_ckpt_path))
        mlflow.log_metric("best_val_auc", best_auc)

        # Log the model with the MLflow PyTorch flavour
        mlflow.pytorch.log_model(model, artifact_path="model")

        print(f"\nTraining complete. Best val AUC: {best_auc:.4f}")
        print(f"Checkpoint: {best_ckpt_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a chest X-ray classifier.")
    parser.add_argument(
        "--model",
        choices=list(MODEL_REGISTRY.keys()),
        required=True,
        help="Model architecture to train.",
    )
    parser.add_argument("--epochs",     type=int,   default=20)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--data_dir",   type=str,   default="data/chest_xray")
    parser.add_argument("--num_workers",type=int,   default=4)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument(
        "--mlflow_tracking_uri", type=str, default="mlruns",
        help="MLflow tracking URI (local path or remote server).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        model_name=args.model,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        num_workers=args.num_workers,
        checkpoint_dir=args.checkpoint_dir,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
    )
