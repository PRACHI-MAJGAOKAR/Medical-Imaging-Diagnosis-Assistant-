# ============================================================
# Stage 1: dependency builder
# ============================================================
FROM python:3.10-slim AS builder

# System packages needed to compile some Python wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libglib2.0-0 \
        libgl1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY requirements.txt .

# Install into a dedicated prefix so we can copy cleanly in Stage 2
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ============================================================
# Stage 2: runtime image
# ============================================================
FROM python:3.10-slim AS runtime

# Minimal runtime system libraries (OpenCV, torch, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

WORKDIR /app

# Copy application source
COPY src/  /app/src/
COPY app/  /app/app/

# Expose FastAPI and Streamlit ports
EXPOSE 8000
EXPOSE 8501

# Default environment variables (overridable via docker-compose)
ENV MLFLOW_TRACKING_URI=/app/mlruns \
    REGISTERED_MODEL_NAME=MedicalDiagnosisModel \
    MODEL_STAGE=Production \
    API_URL=http://api:8000 \
    PYTHONPATH=/app/src

# Default command — override in docker-compose per service
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]
