import streamlit as st
import requests
from PIL import Image
import io


# =========================================================
# AETHERVISION DASHBOARD
# =========================================================

API_URL = "http://127.0.0.1:8000/predict"


# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------

st.set_page_config(
    page_title="AetherVision",
    page_icon="👁️",
    layout="wide"
)


# ---------------------------------------------------------
# CUSTOM STYLE
# ---------------------------------------------------------

st.markdown(
    """
    <style>

    .main-title {
        font-size: 3rem;
        font-weight: 800;
        color: #6C63FF;
        margin-bottom: 0;
    }

    .subtitle {
        font-size: 1.1rem;
        color: #777777;
        margin-bottom: 2rem;
    }

    .prediction-box {
        padding: 25px;
        border-radius: 15px;
        background-color: #f5f5ff;
        text-align: center;
        margin-top: 20px;
    }

    .prediction-class {
        font-size: 2.5rem;
        font-weight: 800;
        color: #6C63FF;
    }

    .confidence {
        font-size: 1.4rem;
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.markdown(
    '<div class="main-title">👁️ AetherVision</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered Cat vs Dog Image Classification'
    '</div>',
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.header("⚙️ Model Information")

    st.write("**Architecture:** EfficientNet-B0")
    st.write("**Task:** Image Classification")
    st.write("**Classes:** Cat / Dog")
    st.write("**Inference Device:** Apple MPS")

    st.divider()

    st.info(
        "Upload an image and AetherVision "
        "will classify it using the trained model."
    )


# ---------------------------------------------------------
# IMAGE UPLOAD
# ---------------------------------------------------------

st.subheader("📷 Upload an Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

if uploaded_file is not None:

    image_bytes = uploaded_file.read()

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    col1, col2 = st.columns(2)

    # -----------------------------------------------------
    # IMAGE
    # -----------------------------------------------------

    with col1:

        st.subheader("Input Image")

        st.image(
            image,
            use_container_width=True
        )

    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    with col2:

        st.subheader("Prediction")

        if st.button(
            "🚀 Analyze Image",
            use_container_width=True
        ):

            with st.spinner(
                "AetherVision is analyzing the image..."
            ):

                try:

                    response = requests.post(
                        API_URL,
                        files={
                            "file": (
                                uploaded_file.name,
                                image_bytes,
                                uploaded_file.type
                            )
                        },
                        timeout=60
                    )

                    response.raise_for_status()

                    result = response.json()

                    predicted_class = result[
                        "class_name"
                    ]

                    confidence = result[
                        "confidence"
                    ]

                    device = result[
                        "device"
                    ]

                    # -------------------------------------
                    # RESULT
                    # -------------------------------------

                    st.markdown(
                        f"""
                        <div class="prediction-box">

                        <div class="prediction-class">
                        {predicted_class.upper()}
                        </div>

                        <div class="confidence">
                        Confidence:
                        {confidence * 100:.2f}%
                        </div>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.success(
                        "Prediction completed successfully!"
                    )

                    st.write(
                        f"⚡ Device: `{device}`"
                    )

                except requests.exceptions.ConnectionError:

                    st.error(
                        "Could not connect to AetherVision API. "
                        "Make sure FastAPI is running."
                    )

                except Exception as e:

                    st.error(
                        f"Prediction failed: {e}"
                    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "AetherVision • EfficientNet-B0 • "
    "PyTorch • FastAPI • Streamlit"
)