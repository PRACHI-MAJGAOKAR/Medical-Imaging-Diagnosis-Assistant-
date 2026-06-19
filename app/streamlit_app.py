"""
app/streamlit_app.py
Streamlit frontend for the Medical Imaging Diagnosis Assistant.

Usage:
    streamlit run app/streamlit_app.py
"""

import base64
import io
import os

import requests
import streamlit as st
from PIL import Image

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_URL = os.getenv("API_URL", "http://localhost:8000")
PREDICT_ENDPOINT = f"{API_URL}/predict"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Chest X-Ray Diagnosis",
    page_icon="🫁",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Custom CSS for a clean, clinical look
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    /* Main background */
    .main { background-color: #0f1117; }

    /* Card-style containers */
    .result-card {
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
        text-align: center;
    }
    .card-pneumonia {
        background: linear-gradient(135deg, #3d0000 0%, #7a0000 100%);
        border: 1px solid #ff4b4b;
    }
    .card-normal {
        background: linear-gradient(135deg, #003d1a 0%, #006b2e 100%);
        border: 1px solid #00c853;
    }
    .prediction-label {
        font-size: 2.4rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        margin: 0;
    }
    .confidence-label {
        font-size: 1.1rem;
        opacity: 0.85;
        margin-top: 0.25rem;
    }
    .gradcam-caption {
        font-size: 0.85rem;
        color: #a0a0b0;
        text-align: center;
        margin-top: 0.5rem;
        font-style: italic;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("🫁 Chest X-Ray Diagnosis Assistant")
st.markdown(
    "Upload a chest X-ray image to receive an AI-powered assessment "
    "(**Normal** vs **Pneumonia**) with a Grad-CAM visualisation showing "
    "which regions of the image most influenced the prediction."
)
st.divider()

# ---------------------------------------------------------------------------
# File upload
# ---------------------------------------------------------------------------

uploaded_file = st.file_uploader(
    "Choose a chest X-ray image",
    type=["jpg", "jpeg", "png"],
    help="Supports JPEG and PNG formats. Images are processed at 224×224 px.",
)

if uploaded_file is not None:
    # Show the uploaded image
    col_img, col_spacer = st.columns([1, 0.05])
    with col_img:
        st.image(uploaded_file, caption="Uploaded X-Ray", use_column_width=True)

    st.divider()

    # Send to FastAPI
    with st.spinner("Analysing image — please wait..."):
        try:
            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type,
                )
            }
            response = requests.post(PREDICT_ENDPOINT, files=files, timeout=60)

            if response.status_code != 200:
                st.error(
                    f"API error {response.status_code}: {response.text}"
                )
                st.stop()

            result = response.json()

        except requests.exceptions.ConnectionError:
            st.error(
                "⚠️ Could not connect to the prediction API. "
                f"Make sure the FastAPI service is running at **{API_URL}**."
            )
            st.stop()
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")
            st.stop()

    # ------------------------------------------------------------------
    # Display prediction result
    # ------------------------------------------------------------------
    prediction  = result.get("prediction", "Unknown")
    confidence  = result.get("confidence", 0.0)
    gradcam_b64 = result.get("gradcam_image", "")

    is_pneumonia = prediction.lower() == "pneumonia"
    card_class   = "card-pneumonia" if is_pneumonia else "card-normal"
    emoji        = "🔴" if is_pneumonia else "🟢"

    st.subheader("Prediction Result")
    st.markdown(
        f"""
        <div class="result-card {card_class}">
            <p class="prediction-label">{emoji} {prediction.upper()}</p>
            <p class="confidence-label">Confidence: <strong>{confidence * 100:.1f}%</strong></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # Confidence bar
    # ------------------------------------------------------------------
    st.markdown("**Pneumonia Probability**")
    pneumonia_prob = confidence if is_pneumonia else 1.0 - confidence
    st.progress(float(pneumonia_prob))
    st.caption(f"{pneumonia_prob * 100:.1f}% probability of Pneumonia")

    st.divider()

    # ------------------------------------------------------------------
    # Grad-CAM visualisation
    # ------------------------------------------------------------------
    st.subheader("Grad-CAM Heatmap")

    if gradcam_b64:
        gradcam_bytes = base64.b64decode(gradcam_b64)
        gradcam_image = Image.open(io.BytesIO(gradcam_bytes))
        st.image(gradcam_image, caption="Grad-CAM Overlay", use_column_width=True)
        st.markdown(
            '<p class="gradcam-caption">'
            "The highlighted region shows the area of the X-ray that most "
            "influenced the model's prediction. Warmer colours (red/orange) "
            "indicate higher importance."
            "</p>",
            unsafe_allow_html=True,
        )
    else:
        st.info("Grad-CAM visualisation unavailable for this prediction.")

    st.divider()

    # ------------------------------------------------------------------
    # Disclaimer
    # ------------------------------------------------------------------
    st.warning(
        "⚠️ **Medical Disclaimer**: This tool is intended for research and "
        "educational purposes only. It is **not** a substitute for professional "
        "medical diagnosis. Always consult a qualified radiologist or physician "
        "for clinical decisions."
    )
