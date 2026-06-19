"""
tests/test_evaluate.py
CI gate: load the best saved checkpoint and assert test-set metrics
are above the required thresholds.

    pytest tests/test_evaluate.py

Environment variables:
    CHECKPOINT_PATH  – path to the .pth checkpoint (default: checkpoints/best.pth)
    DATA_DIR         – chest_xray root (default: data/chest_xray)
    ACCURACY_THRESHOLD – minimum acceptable test accuracy (default: 0.80)
    AUC_THRESHOLD      – minimum acceptable test AUC (default: 0.85)
"""

import glob
import os
import sys
from pathlib import Path

import pytest
import torch

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evaluate import evaluate, load_model_from_checkpoint

# ---------------------------------------------------------------------------
# Configuration (overridable via environment variables)
# ---------------------------------------------------------------------------

ACCURACY_THRESHOLD = float(os.getenv("ACCURACY_THRESHOLD", "0.80"))
AUC_THRESHOLD      = float(os.getenv("AUC_THRESHOLD", "0.85"))
DATA_DIR           = os.getenv("DATA_DIR", "data/chest_xray")


def _resolve_checkpoint() -> str:
    """
    Find the best checkpoint to evaluate.
    Priority:
      1. CHECKPOINT_PATH environment variable
      2. checkpoints/best.pth (single canonical best)
      3. Any *.pth file in checkpoints/ with 'best' in the name
      4. Any *.pth file in checkpoints/
    """
    # 1. Explicit env var
    env_path = os.getenv("CHECKPOINT_PATH", "")
    if env_path and Path(env_path).exists():
        return env_path

    # 2. Canonical best checkpoint
    canonical = Path("checkpoints") / "best.pth"
    if canonical.exists():
        return str(canonical)

    # 3. Any *_best.pth in checkpoints/
    best_files = glob.glob("checkpoints/*_best.pth")
    if best_files:
        # Pick the most recently modified one
        return max(best_files, key=os.path.getmtime)

    # 4. Any .pth
    any_files = glob.glob("checkpoints/*.pth")
    if any_files:
        return max(any_files, key=os.path.getmtime)

    return ""


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def model_and_metrics():
    """Load the best model and run evaluation once per test session."""
    ckpt_path = _resolve_checkpoint()
    if not ckpt_path:
        pytest.skip(
            "No model checkpoint found. "
            "Train a model first or set CHECKPOINT_PATH."
        )

    if not Path(DATA_DIR).exists():
        pytest.skip(
            f"Test data directory not found: {DATA_DIR}. "
            "Download the dataset before running CI evaluation."
        )

    model = load_model_from_checkpoint(ckpt_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metrics = evaluate(
        model=model,
        data_dir=DATA_DIR,
        batch_size=32,
        num_workers=2,
        device=device,
    )
    return metrics


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_accuracy_above_threshold(model_and_metrics):
    """Test accuracy must be >= ACCURACY_THRESHOLD."""
    accuracy = model_and_metrics["accuracy"]
    assert accuracy >= ACCURACY_THRESHOLD, (
        f"Model accuracy {accuracy:.4f} is below the required threshold "
        f"of {ACCURACY_THRESHOLD:.2f}. "
        "Check recent changes for regressions."
    )


def test_auc_above_threshold(model_and_metrics):
    """Test AUC must be >= AUC_THRESHOLD."""
    auc = model_and_metrics["auc"]
    assert auc >= AUC_THRESHOLD, (
        f"Model AUC {auc:.4f} is below the required threshold "
        f"of {AUC_THRESHOLD:.2f}. "
        "Check recent changes for regressions."
    )


def test_metrics_are_present(model_and_metrics):
    """All expected metric keys must exist in the evaluation output."""
    required_keys = {"accuracy", "auc", "precision", "recall", "f1"}
    missing = required_keys - set(model_and_metrics.keys())
    assert not missing, f"Missing metric keys: {missing}"


def test_precision_recall_non_zero(model_and_metrics):
    """Precision and recall should both be non-zero (model is not degenerate)."""
    assert model_and_metrics["precision"] > 0.0, (
        "Precision is 0 — the model may be predicting only one class."
    )
    assert model_and_metrics["recall"] > 0.0, (
        "Recall is 0 — the model may be predicting only one class."
    )
