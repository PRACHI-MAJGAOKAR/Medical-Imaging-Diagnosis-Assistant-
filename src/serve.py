"""
serve.py
FastAPI inference server.

Endpoints
---------
POST /predict
    Accepts a multipart image upload.
    Loads the Production model from MLflow Model Registry.
    Returns JSON: {prediction, confidence, gradcam_image (base64 PNG)}.

GET /health
    Returns 200 OK if the service is running.

Run locally:
    uvicorn serve:app --host 0.0.0.0 --port 8000 --reload
"""

import base64
import io
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

# Make src/ importable when module is imported from the project root
sys.path.insert(0, str(Path(__file__).parent))

from gradcam import generate_gradcam
from preprocess import get_val_transforms

# ---------------------------------------------------------------------------
# Configuration (read from environment with sensible defaults)
# ---------------------------------------------------------------------------

MLFLOW_TRACKING_URI   = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "MedicalDiagnosisModel")
MODEL_STAGE           = os.getenv("MODEL_STAGE", "Production")
CLASS_NAMES           = ["Normal", "Pneumonia"]

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Medical Imaging Diagnosis API",
    description="Chest X-ray Pneumonia Detection with Grad-CAM",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Model loading (cached for the lifetime of the process)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_production_model() -> nn.Module:
    """
    Load the Production stage model from the MLflow Model Registry.
    Cached so the model is only loaded once.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"models:/{REGISTERED_MODEL_NAME}/{MODEL_STAGE}"
    print(f"Loading model from: {model_uri}")
    model = mlflow.pytorch.load_model(model_uri, map_location="cpu")
    model.eval()
    print("Model loaded successfully.")
    return model


def get_model() -> nn.Module:
    """Return the cached production model, loading it on first call."""
    return _load_production_model()


# ---------------------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------------------

class PredictionResponse(BaseModel):
    prediction:    str
    confidence:    float
    gradcam_image: str   # base64-encoded PNG


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _bytes_to_rgb(raw_bytes: bytes) -> np.ndarray:
    """Convert raw image bytes to a numpy RGB array."""
    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    return np.array(pil_img, dtype=np.uint8)


def _ndarray_to_b64png(img_rgb: np.ndarray) -> str:
    """Encode a uint8 RGB numpy array as a base64 PNG string."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    success, buf = cv2.imencode(".png", img_bgr)
    if not success:
        raise RuntimeError("Failed to encode Grad-CAM image as PNG.")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["ops"])
async def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(file: UploadFile = File(...)):
    """
    Run inference on an uploaded chest X-ray image.

    Parameters
    ----------
    file : UploadFile
        The chest X-ray image (JPEG or PNG, up to any reasonable size).

    Returns
    -------
    JSON with:
        prediction    – 'Normal' or 'Pneumonia'
        confidence    – probability of Pneumonia (float in [0, 1])
        gradcam_image – base64-encoded PNG of the Grad-CAM overlay
    """
    # Validate content type
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {file.content_type}. "
                   "Please upload a JPEG or PNG image.",
        )

    raw = await file.read()

    try:
        original_rgb = _bytes_to_rgb(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read image: {exc}")

    # Preprocess
    transform = get_val_transforms()
    augmented = transform(image=original_rgb)
    tensor = augmented["image"].unsqueeze(0)  # (1, 3, 224, 224)

    # Load model and infer
    model = get_model()
    with torch.no_grad():
        logit = model(tensor).squeeze()
        prob  = torch.sigmoid(logit).item()

    predicted_class = 1 if prob >= 0.5 else 0
    label = CLASS_NAMES[predicted_class]
    confidence = prob if predicted_class == 1 else 1.0 - prob

    # Grad-CAM
    try:
        blended = generate_gradcam(
            model=model,
            image_tensor=tensor,
            original_image_rgb=original_rgb,
            target_class=1,
            alpha=0.4,
        )
        gradcam_b64 = _ndarray_to_b64png(blended)
    except Exception as exc:
        # Grad-CAM failure should not block the prediction
        print(f"Grad-CAM generation failed: {exc}")
        gradcam_b64 = ""

    return PredictionResponse(
        prediction=label,
        confidence=round(confidence, 4),
        gradcam_image=gradcam_b64,
    )
