"""
register_model.py
Query MLflow for all runs in the ChestXRay-Pneumonia experiment,
pick the run with the highest val_auc, register it in the MLflow
Model Registry under 'MedicalDiagnosisModel', and transition it
to the Production stage.

Usage:
    python register_model.py [--tracking_uri mlruns]
"""

import argparse
import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


EXPERIMENT_NAME = "ChestXRay-Pneumonia"
REGISTERED_MODEL_NAME = "MedicalDiagnosisModel"
METRIC_KEY = "best_val_auc"


def find_best_run(client: MlflowClient, experiment_name: str) -> mlflow.entities.Run:
    """Return the run with the highest *METRIC_KEY* in *experiment_name*."""
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError(
            f"Experiment '{experiment_name}' not found. "
            "Train at least one model before registering."
        )

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="",
        order_by=[f"metrics.{METRIC_KEY} DESC"],
        max_results=1,
    )

    if not runs:
        raise RuntimeError(
            f"No runs found in experiment '{experiment_name}'."
        )

    best_run = runs[0]
    best_auc = best_run.data.metrics.get(METRIC_KEY, "N/A")
    print(f"Best run: {best_run.info.run_id}")
    print(f"  Model : {best_run.data.params.get('model', 'unknown')}")
    print(f"  {METRIC_KEY}: {best_auc}")
    return best_run


def register_and_promote(
    tracking_uri: str = "mlruns",
) -> None:
    """
    Main entry-point:
    1. Find the best MLflow run by val AUC.
    2. Register the logged model artifact in the Model Registry.
    3. Transition the new version to Production (archive previous Production).

    Parameters
    ----------
    tracking_uri : str
        MLflow tracking URI (local path or HTTP server).
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    best_run = find_best_run(client, EXPERIMENT_NAME)
    run_id   = best_run.info.run_id

    # Build the model URI pointing to the logged PyTorch model
    model_uri = f"runs:/{run_id}/model"

    print(f"\nRegistering model from URI: {model_uri}")

    # Register the model — creates a new version each call
    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
    )
    print(
        f"Registered '{REGISTERED_MODEL_NAME}' version {model_version.version}"
    )

    # Archive any existing Production versions
    prod_versions = client.get_latest_versions(
        REGISTERED_MODEL_NAME, stages=["Production"]
    )
    for v in prod_versions:
        if v.version != model_version.version:
            client.transition_model_version_stage(
                name=REGISTERED_MODEL_NAME,
                version=v.version,
                stage="Archived",
                archive_existing_versions=False,
            )
            print(f"Archived old Production version {v.version}")

    # Promote the new version to Production
    client.transition_model_version_stage(
        name=REGISTERED_MODEL_NAME,
        version=model_version.version,
        stage="Production",
        archive_existing_versions=True,
    )
    print(
        f"\n✓ '{REGISTERED_MODEL_NAME}' v{model_version.version} "
        f"is now in Production."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Register the best MLflow model in the Model Registry."
    )
    parser.add_argument(
        "--tracking_uri",
        default="mlruns",
        help="MLflow tracking URI (default: mlruns).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    register_and_promote(tracking_uri=args.tracking_uri)
