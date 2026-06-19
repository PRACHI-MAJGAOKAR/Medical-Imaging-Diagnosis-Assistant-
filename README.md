# Medical Imaging Diagnosis Assistant

An end-to-end deep learning pipeline for chest X-ray pneumonia detection.
Upload a chest X-ray → receive a **Normal / Pneumonia** prediction with a **Grad-CAM heatmap** showing which region of the image drove the model's decision.

---

## Architecture Overview

```
data/chest_xray/          ← Kaggle dataset (not committed)
         │
         ▼
  preprocess.py           ← OpenCV + albumentations
         │
         ▼
  dataset.py              ← PyTorch Dataset / DataLoaders
         │
         ▼
  train.py ──────────────── MLflow experiment tracking
         │                         │
         ▼                         ▼
  checkpoints/             mlruns/ (AUC, loss, params)
         │
         ▼
  register_model.py       ← Best model → MLflow Model Registry (Production)
         │
         ▼
  serve.py (FastAPI)      ← POST /predict → JSON {prediction, confidence, gradcam}
         │
         ▼
  streamlit_app.py        ← Browser UI (upload → heatmap display)
```

**Three models compete:**

| Architecture | Strategy |
|---|---|
| `custom_cnn` | 4-block CNN trained from scratch |
| `resnet50` | ImageNet ResNet-50, last two residual groups fine-tuned |
| `efficientnet` | ImageNet EfficientNet-B0, classifier head replaced |

---

## Dataset Setup

1. Download the [Kaggle Chest X-Ray Pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset.
2. Extract it so the layout matches:

```
medical-imaging-diagnosis/
└── data/
    └── chest_xray/
        ├── train/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        ├── val/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        └── test/
            ├── NORMAL/
            └── PNEUMONIA/
```

The `data/` directory is git-ignored and never committed.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-org>/medical-imaging-diagnosis.git
cd medical-imaging-diagnosis

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install pinned dependencies
pip install -r requirements.txt
```

---

## Training Models

All three models share the same training loop. Only the `--model` flag changes.

```bash
# Train from the src/ directory (or set PYTHONPATH=src)
cd src

# Fine-tune ResNet-50 (recommended starting point)
python train.py --model resnet50 --epochs 20 --lr 1e-4 --batch_size 32

# Fine-tune EfficientNet-B0
python train.py --model efficientnet --epochs 20 --lr 1e-4 --batch_size 32

# Train custom CNN from scratch (needs more epochs)
python train.py --model custom_cnn --epochs 40 --lr 1e-3 --batch_size 32

# Override data dir, checkpoint dir, and MLflow URI
python train.py \
    --model resnet50 \
    --epochs 30 \
    --lr 5e-5 \
    --batch_size 16 \
    --data_dir ../data/chest_xray \
    --checkpoint_dir ../checkpoints \
    --mlflow_tracking_uri ../mlruns
```

Best checkpoints are saved automatically to `checkpoints/<model>_best.pth`.

---

## MLflow Experiment Tracking

Launch the MLflow UI to compare all runs:

```bash
mlflow ui --backend-store-uri mlruns --port 5000
```

Then open [http://localhost:5000](http://localhost:5000).

Tracked per epoch:
- `train_loss`, `val_loss`
- `val_accuracy`, `val_auc`

Tracked per run:
- `best_val_auc`
- Hyper-parameters: `model`, `lr`, `epochs`, `batch_size`
- Model artifact (PyTorch flavour)

---

## Registering the Best Model

After training all three architectures, promote the best-performing run to the MLflow Model Registry:

```bash
python src/register_model.py --tracking_uri mlruns
```

This script:
1. Queries all runs in the `ChestXRay-Pneumonia` experiment.
2. Selects the run with the highest `best_val_auc`.
3. Registers it as `MedicalDiagnosisModel` in the registry.
4. Transitions it to the **Production** stage.

---

## Running the API (standalone)

```bash
cd src
uvicorn serve:app --host 0.0.0.0 --port 8000 --reload
```

**Endpoint:** `POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
     -F "file=@/path/to/xray.jpg"
```

**Response:**

```json
{
  "prediction": "Pneumonia",
  "confidence": 0.9423,
  "gradcam_image": "<base64-encoded PNG>"
}
```

---

## Running the Streamlit Frontend (standalone)

Make sure the FastAPI service is running first, then:

```bash
streamlit run app/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501).

---

## Running with Docker Compose

The fastest way to spin up the full stack:

```bash
# 1. Register the best model (must be done before starting Docker)
python src/register_model.py --tracking_uri mlruns

# 2. Launch both services with a single command
docker-compose up --build
```

| Service | URL |
|---|---|
| FastAPI API | http://localhost:8000 |
| Streamlit UI | http://localhost:8501 |
| API health | http://localhost:8000/health |

The `mlruns/` directory is mounted as a read-only volume into both containers,
so the registered model weights are accessible without copying them into the image.

To stop:
```bash
docker-compose down
```

---

## Running Tests Locally

```bash
pytest tests/test_evaluate.py -v
```

The test suite:
- Locates the best checkpoint in `checkpoints/` (or uses `CHECKPOINT_PATH` env var).
- Runs full evaluation on the **test** split.
- Asserts `accuracy >= 0.80` and `AUC >= 0.85`.
- Fails (and in CI, blocks the merge) if either threshold is not met.

Override thresholds:
```bash
ACCURACY_THRESHOLD=0.82 AUC_THRESHOLD=0.90 pytest tests/test_evaluate.py
```

---

## Evaluating a Specific Checkpoint

```bash
python src/evaluate.py \
    --checkpoint checkpoints/resnet50_best.pth \
    --data_dir data/chest_xray
```

Outputs: accuracy, AUC, precision, recall, F1, confusion matrix.

---

## Understanding the Grad-CAM Output

**Gradient-weighted Class Activation Mapping (Grad-CAM)** highlights the spatial regions of the input X-ray that had the largest influence on the model's prediction.

- **Warm colours (red/orange):** High importance — the model focused heavily on these regions.
- **Cool colours (blue/green):** Low importance — these regions contributed little to the decision.

For pneumonia detection, the heatmap typically highlights consolidations, infiltrates, or opacities in the lung fields. In normal cases, the heatmap is usually more diffuse.

**Target layers by architecture:**

| Model | Grad-CAM Target Layer |
|---|---|
| `custom_cnn` | `conv4` block (last convolutional block) |
| `resnet50` | `backbone.layer4[-1]` (final residual block) |
| `efficientnet` | `backbone.features[-1]` (last MBConv block) |

---

## CI/CD Pipeline

GitHub Actions runs on every push to `main`:

1. Checks out the repository.
2. Sets up Python 3.10.
3. Installs pinned requirements.
4. Restores cached checkpoints and MLflow artifacts.
5. Runs `pytest tests/test_evaluate.py`.
6. If the evaluation fails, posts a comment to the PR:
   > *"Model performance dropped below threshold."*

Configure the accuracy / AUC thresholds by modifying the `env:` block in `.github/workflows/ci.yml`.

---

## Project Structure

```
medical-imaging-diagnosis/
├── data/                        # gitignored — place dataset here
├── src/
│   ├── preprocess.py            # OpenCV + albumentations pipeline
│   ├── dataset.py               # PyTorch Dataset + DataLoader factory
│   ├── models/
│   │   ├── __init__.py          # MODEL_REGISTRY
│   │   ├── custom_cnn.py        # 4-block CNN from scratch
│   │   ├── resnet50.py          # Fine-tuned ResNet-50
│   │   └── efficientnet.py      # Fine-tuned EfficientNet-B0
│   ├── train.py                 # Training loop + MLflow logging
│   ├── evaluate.py              # Metrics: AUC, accuracy, F1, confusion matrix
│   ├── gradcam.py               # Grad-CAM for all three architectures
│   ├── register_model.py        # Promote best run to MLflow Model Registry
│   └── serve.py                 # FastAPI /predict endpoint
├── app/
│   └── streamlit_app.py         # Browser frontend
├── tests/
│   └── test_evaluate.py         # CI accuracy threshold tests
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions pipeline
├── .gitignore
├── Dockerfile                   # Multi-stage Docker build
├── docker-compose.yml           # api + frontend services
├── requirements.txt             # Pinned dependencies
└── README.md
```

---

## License

This project is released under the MIT License. The Chest X-Ray Pneumonia dataset is provided by Paul Mooney on Kaggle under CC BY 4.0.
