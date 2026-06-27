import os
import json
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
)
import kagglehub

from src.dataloader import load_data, clean_text, lemmatize_text, ensure_nltk_corpora
from logs.logger import logger

DATASET_ID = "jp797498e/twitter-entity-sentiment-analysis"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "sentiment_model.joblib")
TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf.joblib")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")


def preprocess_frame(df):
    df = df.copy()
    df["text"] = df["text"].fillna("").apply(clean_text).apply(lemmatize_text)
    return df


def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def main():
    ensure_nltk_corpora()

    dataset_path = kagglehub.dataset_download(DATASET_ID)
    logger.info("Dataset downloaded to: %s", dataset_path)

    df_train, df_val = load_data(dataset_path)
    df_train = preprocess_frame(df_train)
    df_val = preprocess_frame(df_val)

    tfidf = TfidfVectorizer(
        max_features=50000, ngram_range=(1, 2), min_df=2, max_df=0.95,
        sublinear_tf=True, strip_accents="unicode", lowercase=False,
        token_pattern=r"\b[a-zA-Z]{2,}\b",
    )
    X_train = tfidf.fit_transform(df_train["text"])
    X_val = tfidf.transform(df_val["text"])

    le = LabelEncoder()
    y_train = le.fit_transform(df_train["sentiment"])
    y_val = le.transform(df_val["sentiment"])

    model = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=42)
    model.fit(X_train, y_train)
    logger.info("Model training completed")

    y_pred = model.predict(X_val)               # predict on VALIDATION features
    metrics = evaluate(y_val, y_pred)           # val labels vs val predictions

    logger.info(
        "Validation metrics | accuracy=%.4f balanced_accuracy=%.4f "
        "precision_weighted=%.4f recall_weighted=%.4f f1_weighted=%.4f",
        metrics["accuracy"], metrics["balanced_accuracy"],
        metrics["precision_weighted"], metrics["recall_weighted"],
        metrics["f1_weighted"],
    )

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(tfidf, TFIDF_PATH)
    joblib.dump(le, ENCODER_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved artifacts to %s", MODELS_DIR)


if __name__ == "__main__":
    main()
