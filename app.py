import os
import json
import joblib
import streamlit as st

from src.dataloader import clean_text, lemmatize_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "sentiment_model.joblib")
TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf.joblib")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")


@st.cache_resource
def load_artifacts():
    """Load model, vectorizer, encoder once per session.

    Returns (model, tfidf, le) on success, None if any artifact file is
    missing, or raises with a clear message if a file exists but fails to load.
    """
    missing = [p for p in (MODEL_PATH, TFIDF_PATH, ENCODER_PATH) if not os.path.exists(p)]
    if missing:
        return None
    model = joblib.load(MODEL_PATH)
    tfidf = joblib.load(TFIDF_PATH)
    le = joblib.load(ENCODER_PATH)
    return model, tfidf, le


def predict_sentiment(text, artifacts):
    model, tfidf, le = artifacts
    processed = lemmatize_text(clean_text(text))
    features = tfidf.transform([processed])
    encoded = model.predict(features)
    return le.inverse_transform(encoded)[0]


def load_metrics():
    """Load saved validation metrics, or None if unavailable."""
    if not os.path.exists(METRICS_PATH):
        return None
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (ValueError, OSError):
        return None


def main():
    st.set_page_config(page_title="Twitter Sentiment Analysis", page_icon="🔍")
    st.title("🔍 Twitter Sentiment Analysis")
    st.write(
        "Welcome! This app predicts the sentiment of text using a TF-IDF + "
        "LinearSVC model trained on the Twitter entity sentiment dataset."
    )

    try:
        artifacts = load_artifacts()
    except Exception as exc:  # noqa: BLE001 - surface load errors to the UI
        st.error(
            "Failed to load the model artifacts. This is often a library "
            f"version mismatch.\n\nDetails: {exc}"
        )
        st.stop()

    if artifacts is None:
        st.error("Model artifacts not found. Please run `python train.py` before predicting.")
        st.stop()

    st.success("Model loaded and ready.")

    metrics = load_metrics()
    if metrics is not None:
        st.subheader("Model performance (validation set)")
        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        col2.metric("Balanced accuracy", f"{metrics['balanced_accuracy'] * 100:.2f}%")
        col3.metric("Weighted F1", f"{metrics['f1_weighted'] * 100:.2f}%")
    else:
        st.caption("Train the model to see performance metrics here.")

    st.info("Open the **Sentiment Analysis** page from the sidebar to analyze text.")


if __name__ == "__main__":
    main()
