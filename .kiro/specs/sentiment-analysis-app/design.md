# Design Document

## Overview

This design refactors an existing Twitter entity sentiment analysis project into a clean, reproducible structure with three clearly separated concerns:

1. **Reusable library code** (`src/dataloader.py`) — pure text-preprocessing helpers and a side-effect-free data loader.
2. **One-time training** (`train.py` at the project root) — downloads the dataset, preprocesses, fits the vectorizer/encoder/model, evaluates correctly on the validation set, logs metrics, and persists artifacts with joblib.
3. **Interactive inference** (`app.py` + `pages/page1.py`) — a multipage Streamlit application that loads persisted artifacts via a cached resource and predicts sentiment for user-entered text.

MLflow is removed entirely. Metrics flow to the console and `logs/app.log` through the existing logger. The dataset is the Kaggle dataset `jp797498e/twitter-entity-sentiment-analysis` (`twitter_training.csv`, `twitter_validation.csv`) with columns `tweet_id`, `topic`, `sentiment`, `text`.

The core design principle is **import without side effects**: importing `src.dataloader` must never download data, read CSVs, or train a model. All heavy work happens inside explicitly invoked functions or guarded blocks.

### Goals

- Make preprocessing helpers safely importable from any module.
- Replace the defective `src/model_trainin.py` with a correct, single-purpose `train.py`.
- Persist model + vectorizer + label encoder so the app loads a trained model without retraining.
- Keep dependencies light (no MLflow, no Keras).

### Non-Goals

- Hyperparameter tuning or model-architecture experimentation.
- Real-time retraining from the UI.
- Deployment/packaging concerns beyond local artifact persistence.

## Architecture

### Module Responsibilities

| Module | Responsibility | Side effects at import |
|--------|---------------|------------------------|
| `logs/logger.py` | Configure a singleton logger writing to console + `logs/app.log` | Creates the logs directory and attaches handlers (existing, acceptable) |
| `src/dataloader.py` | Pure preprocessing helpers (`clean_text`, `remove_stopword`, `get_wordnet_pos`, `lemmatize_text`), lazy NLTK corpus guard, and `load_data(dataset_path)` | **None** — no downloads, no CSV reads, no training |
| `train.py` (root) | Orchestrate download → load → preprocess → vectorize → encode → train → evaluate → log → persist | Only when run as `__main__` |
| `app.py` (root) | Streamlit multipage entry: text input, Analyze action, cached artifact loader, prediction display | Streamlit-managed |
| `pages/page1.py` | Secondary analysis page using Streamlit widgets, reusing the same loader and preprocessing | Streamlit-managed |
| `models/` | Stored artifacts: `sentiment_model.joblib`, `tfidf.joblib`, `label_encoder.joblib` | n/a (data dir) |
| `models/mlflow_tracking.py` | **Decommissioned** — not imported by `train.py` or `app.py` | n/a |

### Data Flow

Training flow (`train.py`):

```
kagglehub.dataset_download(DATASET_ID)
        │  dataset_path
        ▼
load_data(dataset_path) ──► (df_train, df_val)   # columns: tweet_id, topic, sentiment, text
        │
        ▼
ensure_nltk_corpora()                            # guarded, runs once
        │
        ▼
df["text"] = df["text"].fillna("").apply(clean_text).apply(lemmatize_text)   # train + val
        │
        ▼
tfidf.fit_transform(df_train["text"]) ──► X_train
tfidf.transform(df_val["text"])       ──► X_val          # same fitted vectorizer
        │
        ▼
le.fit_transform(df_train["sentiment"]) ──► y_train
le.transform(df_val["sentiment"])       ──► y_val        # same fitted encoder
        │
        ▼
model = LinearSVC(...).fit(X_train, y_train)
        │
        ▼
y_pred = model.predict(X_val)                            # predict on VALIDATION features
metrics = evaluate(y_val, y_pred)                        # compare val labels vs val predictions
        │
        ▼
logger.info("Accuracy: %.4f ...", ...)                   # console + file
        │
        ▼
joblib.dump(model, models/sentiment_model.joblib)
joblib.dump(tfidf, models/tfidf.joblib)
joblib.dump(le,    models/label_encoder.joblib)
```

Inference flow (`app.py` / `pages/page1.py`):

```
load_artifacts()  ─(st.cache_resource)─►  (model, tfidf, le)   # once per session
        │
        ▼
user text ─► clean_text ─► lemmatize_text ─► tfidf.transform([text]) ─► model.predict
        │
        ▼
le.inverse_transform(pred)[0] ─► display original sentiment label
```

### Artifact Paths

All paths are derived from a project-root `BASE_DIR` (computed from `__file__`) so they are stable regardless of the current working directory.

| Artifact | Path |
|----------|------|
| Model | `models/sentiment_model.joblib` |
| Vectorizer | `models/tfidf.joblib` |
| Label encoder | `models/label_encoder.joblib` |
| Log file | `logs/app.log` |

## Components and Interfaces

### `src/dataloader.py`

Imports at module top must be lightweight (no `kagglehub.dataset_download(...)` call, no `pd.read_csv(...)`, no `nltk.download(...)` at import). NLTK objects that require corpora are created lazily.

```python
import os
import re
import pandas as pd

# Lightweight imports only. NLTK submodules imported at top is fine;
# corpus *downloads* are deferred to ensure_nltk_corpora().
import nltk
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from nltk.corpus import wordnet, stopwords

from logs.logger import logger

REQUIRED_CORPORA = {
    "corpora/wordnet": "wordnet",
    "corpora/omw-1.4": "omw-1.4",
    "tokenizers/punkt": "punkt",
    "taggers/averaged_perceptron_tagger_eng": "averaged_perceptron_tagger_eng",
    "corpora/stopwords": "stopwords",
}

_CORPORA_READY = False

def ensure_nltk_corpora() -> None:
    """Idempotently download required NLTK corpora the first time helpers run."""
    global _CORPORA_READY
    if _CORPORA_READY:
        return
    for resource_path, package in REQUIRED_CORPORA.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            logger.info("Downloading NLTK corpus: %s", package)
            nltk.download(package, quiet=True)
    _CORPORA_READY = True


def clean_text(text) -> str:
    """Lowercase; strip URLs, mentions, hashtags, non-alpha; normalize whitespace."""
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)     # URLs
    text = re.sub(r"@\w+", "", text)        # mentions
    text = re.sub(r"#\w+", "", text)        # hashtags
    text = re.sub(r"[^a-z\s]", "", text)    # non-alphabetic
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopword(text: str) -> str:
    ensure_nltk_corpora()
    stop_words = set(stopwords.words("english"))
    return " ".join(w for w in text.split() if w not in stop_words)


def get_wordnet_pos(word: str):
    ensure_nltk_corpora()
    tag = pos_tag([word])[0][1][0].upper()
    tag_dict = {"J": wordnet.ADJ, "N": wordnet.NOUN,
                "V": wordnet.VERB, "R": wordnet.ADV}
    return tag_dict.get(tag, wordnet.NOUN)


_lemmatizer = WordNetLemmatizer()

def lemmatize_text(text: str) -> str:
    ensure_nltk_corpora()
    words = [_lemmatizer.lemmatize(w, get_wordnet_pos(w)) for w in text.split()]
    return " ".join(words)


def load_data(dataset_path: str):
    """Load training and validation CSVs into DataFrames.

    Returns (df_train, df_val) each with columns
    [tweet_id, topic, sentiment, text].
    """
    cols = ["tweet_id", "topic", "sentiment", "text"]
    df_train = pd.read_csv(os.path.join(dataset_path, "twitter_training.csv"), names=cols)
    df_val = pd.read_csv(os.path.join(dataset_path, "twitter_validation.csv"), names=cols)
    logger.info("Loaded %d training rows and %d validation rows",
                len(df_train), len(df_val))
    return df_train, df_val
```

Key interface notes:
- `ensure_nltk_corpora()` is the lazy guard required by Requirement 1.3; it is invoked inside the helpers, not at import.
- `load_data` satisfies Requirement 1.6 and contains the only CSV reads.
- The previous import-time `df_val = pd.read_csv(...)`, the `df_val["text"] = ... apply(clean_text)` line, and the top-level `nltk.download(...)` calls are removed (Requirement 1.2).

### `train.py` (project root)

```python
import os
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
    logger.info("Saved artifacts to %s", MODELS_DIR)


if __name__ == "__main__":
    main()
```

Bugfixes addressed (Requirement 4):
- `recall = recall_scorey_train,y_val,average = 'weighted'` (syntax error, wrong operands) → valid `recall_score(y_val, y_pred, average="weighted")`.
- Every metric compares `y_val` against `y_pred` instead of `y_train` against `y_val`.
- `model.save(...".keras")` (invalid for `LinearSVC`, wrong format) → `joblib.dump(model, "...sentiment_model.joblib")`.
- The malformed `logger.info(("Accuracy:", accuracy), ...)` tuple call → a single interpolated `%`-style message (Requirement 2.1).

### `app.py` (Streamlit multipage entry)

```python
import os
import joblib
import streamlit as st

from src.dataloader import clean_text, lemmatize_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "sentiment_model.joblib")
TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf.joblib")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.joblib")


@st.cache_resource
def load_artifacts():
    """Load model, vectorizer, encoder once per session. Returns None if missing."""
    for path in (MODEL_PATH, TFIDF_PATH, ENCODER_PATH):
        if not os.path.exists(path):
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


def main():
    st.title("🔍 Twitter Sentiment Analysis")
    artifacts = load_artifacts()

    if artifacts is None:
        st.error("Model artifacts not found. Please run `python train.py` before predicting.")
        return

    text = st.text_area("Enter text to analyze:")
    if st.button("Analyze"):
        if not text or not text.strip():
            st.warning("Please enter some text to analyze.")
        else:
            sentiment = predict_sentiment(text, artifacts)
            st.success(f"Predicted sentiment: {sentiment}")


if __name__ == "__main__":
    main()
```

The cached loader (Requirement 5.2), missing-artifact handling (5.5), empty-input handling (5.4), and inverse-transform display (5.3) are all centralized here. `load_artifacts` and `predict_sentiment` are reused by `pages/page1.py`.

### `pages/page1.py` (converted analysis page)

The previous file had multiple fatal errors: `from src.model_trainin import model.predict` (invalid syntax), a bare `@st.cache_resource` decorator with no function, and command-line `input(...)`/`print(...)`. The rewrite reuses `app.py`'s loader and preprocessing:

```python
import streamlit as st
from app import load_artifacts, predict_sentiment

st.title("🔍 Sentiment Analysis")

artifacts = load_artifacts()
if artifacts is None:
    st.error("Model artifacts not found. Please run `python train.py` first.")
else:
    raw = st.text_area("Enter text:")
    if st.button("Analyze", key="page1_analyze"):
        if not raw or not raw.strip():
            st.warning("Please enter some text to analyze.")
        else:
            st.success(f"Predicted sentiment: {predict_sentiment(raw, artifacts)}")
```

### `models/mlflow_tracking.py`

Decommissioned. Neither `train.py` nor `app.py` nor `pages/page1.py` imports it (Requirement 6). The file may remain on disk but is no longer wired into the pipeline; metrics are emitted via `logger` instead (Requirement 6.3). If desired it can be deleted, but leaving it unreferenced satisfies the requirements.

## Data Models

### DataFrame Schema

Both `df_train` and `df_val` use the fixed column set (no header row in the CSVs):

| Column | Type | Notes |
|--------|------|-------|
| `tweet_id` | int | Identifier, unused by the model |
| `topic` | str | Entity/topic, unused by the current model |
| `sentiment` | str | Target label (e.g., Positive, Negative, Neutral, Irrelevant) |
| `text` | str | Raw tweet text; overwritten in place with cleaned+lemmatized text during training |

### Feature and Label Spaces

- `X_train`, `X_val`: sparse TF-IDF matrices. `X_val` has the same column dimension as `X_train` because it is produced by the same fitted `TfidfVectorizer`.
- `y_train`, `y_val`: integer-encoded labels from a shared `LabelEncoder`. `le.classes_` holds the sorted unique training labels; `inverse_transform` maps integers back to the original strings.

### Artifact Contracts

| Artifact | Type | Invariant |
|----------|------|-----------|
| `sentiment_model.joblib` | `LinearSVC` | Fitted; `predict` accepts a TF-IDF matrix with `X_train` dimensionality |
| `tfidf.joblib` | `TfidfVectorizer` | Fitted vocabulary; `transform` is deterministic |
| `label_encoder.joblib` | `LabelEncoder` | `inverse_transform(transform(x)) == x` for known labels |

## Error Handling

| Condition | Location | Handling |
|-----------|----------|----------|
| Missing NLTK corpus | `ensure_nltk_corpora` | Caught via `nltk.data.find` `LookupError`; download on demand, set ready flag |
| Dataset download failure | `train.py` | Propagated from `kagglehub`; logged and surfaced as a fatal training error |
| Missing CSV columns / malformed file | `load_data` | `pandas` raises; logged. Names are explicitly supplied so header-less files load correctly |
| `NaN` text values | `preprocess_frame` | `fillna("")` before cleaning so `clean_text` never sees `NaN` |
| Single-class label edge | `evaluate` | `zero_division=0` keeps precision/recall/F1 finite |
| Missing artifacts at inference | `app.load_artifacts` | Returns `None`; UI shows "run train.py" message (Requirement 5.5) |
| Empty / whitespace-only input | `app.main` / `page1` | `st.warning` prompt; prediction skipped (Requirement 5.4) |
| Unseen validation label | `train.py` `le.transform` | Would raise; acceptable because the dataset's validation labels are a subset of training labels. Logged if it occurs |

## Testing Strategy

A dual approach is used:

- **Property-based tests** (minimum 100 iterations each) validate universal behaviors of the pure functions and the artifact/encoder pipelines. Tagged `Feature: sentiment-analysis-app, Property {n}: {text}`.
- **Example / unit / smoke tests** cover import side-effect absence, Streamlit widget presence, missing-artifact and empty-input branches, logging configuration, and the absence of MLflow imports.

Recommended tooling: `pytest` + `hypothesis` for property tests, `streamlit.testing.v1.AppTest` for UI checks, and `unittest.mock` to stub `kagglehub`/NLTK during fast tests.

Property test inputs use mocked/synthetic data (small token corpora, synthetic label arrays, tiny fitted artifacts) so iterations stay cheap and avoid external downloads.

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: clean_text output invariant

For any input value, `clean_text` returns a string that is fully lowercase, contains only `[a-z]` characters separated by single spaces (no leading, trailing, or repeated spaces), and contains no URL, mention (`@...`), hashtag (`#...`), digit, or punctuation token.

**Validates: Requirements 1.4**

### Property 2: lemmatize_text preserves token count and is space-normalized

For any cleaned text string, `lemmatize_text` returns a space-joined string with exactly the same number of whitespace-separated tokens as the input, and re-applying `lemmatize_text` to its own output yields the same token count (stability).

**Validates: Requirements 1.5**

### Property 3: Vectorizer feature-space consistency

For any non-empty training corpus and any validation corpus, after fitting the `TfidfVectorizer` on the training corpus, transforming the validation corpus produces a matrix whose column dimension equals that of the transformed training corpus, using only the training-fitted vocabulary.

**Validates: Requirements 3.3**

### Property 4: LabelEncoder round-trip identity

For any array of label values, fitting a `LabelEncoder` and then applying `inverse_transform(transform(labels))` returns the original labels, and any validation labels drawn from the training label set map to the same integers as in training.

**Validates: Requirements 3.4, 4.2**

### Property 5: Evaluation metrics are valid and prediction-derived

For any pair of equal-length validation label and prediction arrays over a fixed label set, accuracy, balanced accuracy, and weighted precision/recall/F1 are each finite values in the range [0, 1], and a perfect predictor (`y_pred == y_val`) yields a value of 1.0 for accuracy.

**Validates: Requirements 3.6, 3.7, 4.1**

### Property 6: Artifact persistence round-trip fidelity

For any fitted model, vectorizer, and label encoder, persisting them with joblib and loading them back yields artifacts that produce identical vectorizer transforms, identical model predictions, and identical encoder mappings as the originals.

**Validates: Requirements 3.9, 3.10, 4.3**

### Property 7: Predicted label is always a known class

For any non-empty input text, the inference pipeline (`clean_text` → `lemmatize_text` → `tfidf.transform` → `model.predict` → `le.inverse_transform`) produces a sentiment label that is a member of the fitted encoder's class set (`le.classes_`).

**Validates: Requirements 5.3**
