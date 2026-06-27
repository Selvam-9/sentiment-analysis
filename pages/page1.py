import streamlit as st
from app import load_artifacts, predict_sentiment

st.title("🔍 Sentiment Analysis")

try:
    artifacts = load_artifacts()
except Exception as exc:  # noqa: BLE001 - surface load errors to the UI
    st.error(
        "Failed to load the model artifacts. This is often a library "
        f"version mismatch.\n\nDetails: {exc}"
    )
    st.stop()

if artifacts is None:
    st.error("Model artifacts not found. Please run `python train.py` first.")
else:
    raw = st.text_area("Enter text:")
    if st.button("Analyze", key="page1_analyze"):
        if not raw or not raw.strip():
            st.warning("Please enter some text to analyze.")
        else:
            st.success(f"Predicted sentiment: {predict_sentiment(raw, artifacts)}")
