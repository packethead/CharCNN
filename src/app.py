import streamlit as st
import torch
from pathlib import Path

from src.char_cnn import (
    CharCNN,
    encode_url,
    DEVICE,
)

from src.split_cp import (
    predict_split_cp,
)


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "char_cnn.pt"

# Split Conformal threshold obtained from Custom
# calibration set with target coverage = 90%.
Q = 0.009786

MAX_LEN = 300


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Phishing URL Detector",
    page_icon="🛡️",
    layout="centered",
)


# ============================================================
# LOAD TRAINED CHAR-CNN
# ============================================================

@st.cache_resource
def load_model():

    model = CharCNN()

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)

    model.eval()

    return model


model = load_model()


# ============================================================
# PREDICT ONE URL
# ============================================================

@torch.no_grad()
def predict_url(url):

    # --------------------------------------------------------
    # Encode URL using EXACT SAME preprocessing as training
    # --------------------------------------------------------

    encoded = encode_url(
        url,
        max_len=MAX_LEN,
    )

    # Shape:
    # (MAX_LEN,) -> (1, MAX_LEN)

    x = torch.from_numpy(
        encoded
    ).unsqueeze(0)

    x = x.to(DEVICE)

    # --------------------------------------------------------
    # CharCNN
    # --------------------------------------------------------

    logits = model(x)

    phishing_probability = (
        torch.sigmoid(logits)
        .item()
    )

    benign_probability = (
        1.0 - phishing_probability
    )

    # --------------------------------------------------------
    # Split Conformal Prediction
    # --------------------------------------------------------

    cp_result = predict_split_cp(
        [phishing_probability],
        Q,
    )

    prediction = int(
        cp_result["prediction"][0]
    )

    # --------------------------------------------------------
    # Interpret prediction
    #
    # 0  = Benign
    # 1  = Phishing
    # -1 = Abstain / Uncertain
    # --------------------------------------------------------

    if prediction == 1:

        label = "Phishing"
        status = "CONFIDENT"

    elif prediction == 0:

        label = "Benign"
        status = "CONFIDENT"

    else:

        label = "Uncertain"
        status = "ABSTAIN"

    return {
        "label": label,
        "status": status,
        "phishing_probability":
            phishing_probability,
        "benign_probability":
            benign_probability,
        "set_size":
            int(cp_result["set_size"][0]),
        "in_benign":
            bool(cp_result["in_benign"][0]),
        "in_phishing":
            bool(cp_result["in_phishing"][0]),
    }


# ============================================================
# HEADER
# ============================================================

st.title(
    "🛡️ Phishing URL Detector"
)

st.write(
    "Enter a URL to analyze it using "
    "CharCNN with Split Conformal Prediction."
)

st.caption(
    "Zero-shot URL analysis • No retraining required"
)


# ============================================================
# URL INPUT
# ============================================================

url = st.text_input(
    "Enter URL",
    placeholder="https://example.com/login",
)


# ============================================================
# ANALYZE
# ============================================================

if st.button(
    "🔍 Analyze URL",
    use_container_width=True,
):

    if not url.strip():

        st.warning(
            "Please enter a URL."
        )

    else:

        clean_url = url.strip()

        try:

            with st.spinner(
                "Analyzing URL..."
            ):

                result = predict_url(
                    clean_url
                )

        except Exception as e:

            st.error(
                "An error occurred while "
                "analyzing this URL."
            )

            st.exception(e)

            st.stop()

        # ====================================================
        # RESULT
        # ====================================================

        st.divider()

        # ----------------------------------------------------
        # PHISHING
        # ----------------------------------------------------

        if result["label"] == "Phishing":

            st.error(
                "🚨 PHISHING DETECTED"
            )

            st.write(
                "The model predicts this URL "
                "as phishing."
            )

            st.metric(
                "Model Probability",
                (
                    f"{result['phishing_probability'] * 100:.2f}% "
                    "phishing"
                ),
            )

            st.success(
                "✓ Split CP: CONFIDENT"
            )

            st.write(
                "The prediction passed the "
                "conformal confidence criterion."
            )

        # ----------------------------------------------------
        # BENIGN
        # ----------------------------------------------------

        elif result["label"] == "Benign":

            st.success(
                "✅ BENIGN"
            )

            st.write(
                "The model predicts this URL "
                "as benign."
            )

            st.metric(
                "Model Probability",
                (
                    f"{result['benign_probability'] * 100:.2f}% "
                    "benign"
                ),
            )

            st.success(
                "✓ Split CP: CONFIDENT"
            )

            st.write(
                "The prediction passed the "
                "conformal confidence criterion."
            )

        # ----------------------------------------------------
        # UNCERTAIN / ABSTAIN
        # ----------------------------------------------------

        else:

            st.warning(
                "⚠️ UNCERTAIN"
            )

            st.write(
                "The system is not sufficiently "
                "confident to provide a final "
                "classification."
            )

            st.info(
                "👨‍💻 Recommended action:\n\n"
                "Send this URL to a security analyst "
                "for review."
            )

            st.warning(
                "The system intentionally abstained "
                "instead of making an unreliable decision."
            )

        # ====================================================
        # MODEL OUTPUT
        # ====================================================

        st.divider()

        st.subheader(
            "Model Output"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Phishing Probability",
                (
                    f"{result['phishing_probability'] * 100:.2f}%"
                ),
            )

        with col2:

            st.metric(
                "Benign Probability",
                (
                    f"{result['benign_probability'] * 100:.2f}%"
                ),
            )

        # ====================================================
        # CONFORMAL PREDICTION
        # ====================================================

        st.subheader(
            "Conformal Prediction"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "CP Threshold (q)",
                f"{Q:.6f}",
            )

        with col2:

            st.metric(
                "CP Status",
                result["status"],
            )

        # ====================================================
        # TECHNICAL DETAILS
        # ====================================================

        with st.expander(
            "🔬 Technical Details"
        ):

            st.write(
                f"**Prediction set size:** "
                f"{result['set_size']}"
            )

            st.write(
                f"**Benign included:** "
                f"{result['in_benign']}"
            )

            st.write(
                f"**Phishing included:** "
                f"{result['in_phishing']}"
            )

            st.write(
                f"**Conformal threshold:** "
                f"{Q:.6f}"
            )

            st.write(
                "**Target coverage:** 90%"
            )

            st.write(
                "**Base model:** CharCNN"
            )

            st.write(
                "**Uncertainty method:** "
                "Split Conformal Prediction"
            )

            st.write(
                "**Maximum URL length:** "
                f"{MAX_LEN} characters"
            )

        # ====================================================
        # URL
        # ====================================================

        with st.expander(
            "🔗 Analyzed URL"
        ):

            st.code(
                clean_url
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Research prototype — "
    "CharCNN + Split Conformal Prediction"
)
