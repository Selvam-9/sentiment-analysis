# Implementation Plan: Sentiment Analysis App

## Overview

This plan refactors the project into three separated concerns — side-effect-free library code (`src/dataloader.py`), a one-time training script (`train.py`), and an interactive Streamlit app (`app.py` + `pages/page1.py`) — while removing MLflow and Keras. Tasks are sequenced so each builds on the previous: pure helpers first, then the training pipeline and inference loader, then the secondary page, then the MLflow decommission audit, with property and unit tests placed close to the code they validate.

## Tasks

- [ ] 1. Refactor `src/dataloader.py` into pure, side-effect-free helpers
  - [x] 1.1 Rewrite `src/dataloader.py` with reusable helpers and lazy loading
    - Remove all import-time side effects: delete top-level `pd.read_csv(...)`, the import-time `df_val["text"] = ...apply(clean_text)` line, and top-level `nltk.download(...)` calls
    - Implement `ensure_nltk_corpora()` as an idempotent lazy guard using `nltk.data.find` / `nltk.download(..., quiet=True)` with a module-level `_CORPORA_READY` flag
    - Implement `clean_text` (lowercase; strip URLs, mentions, hashtags, non-alpha; normalize whitespace), `remove_stopword`, `get_wordnet_pos`, and `lemmatize_text` (each invoking `ensure_nltk_corpora()` before using corpora)
    - Implement `load_data(dataset_path)` returning `(df_train, df_val)` from `twitter_training.csv` / `twitter_validation.csv` with columns `tweet_id, topic, sentiment, text` (the only CSV reads)
    - Fix logger interpolation to use `%`-style args (e.g. `logger.info("Loaded %d training rows...", ...)`)
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 2.1_

  - [ ]* 1.2 Write property test for `clean_text`
    - **Property 1: clean_text output invariant**
    - **Validates: Requirements 1.4**

  - [ ]* 1.3 Write property test for `lemmatize_text`
    - **Property 2: lemmatize_text preserves token count and is space-normalized**
    - **Validates: Requirements 1.5**

  - [ ]* 1.4 Write unit test for import side-effect absence
    - Import `src.dataloader` with `kagglehub`, `pd.read_csv`, and `nltk.download` mocked/patched, asserting none are called at import time and the four helpers are exposed
    - _Requirements: 1.1, 1.2_

- [ ] 2. Create `train.py` at project root (replacing `src/model_trainin.py`)
  - [x] 2.1 Implement the training pipeline in `train.py`
    - Define `BASE_DIR`, `MODELS_DIR`, and artifact paths (`sentiment_model.joblib`, `tfidf.joblib`, `label_encoder.joblib`) derived from `__file__`
    - Download via `kagglehub.dataset_download("jp797498e/twitter-entity-sentiment-analysis")`, then `load_data(...)`
    - Implement `preprocess_frame(df)` applying `fillna("")` → `clean_text` → `lemmatize_text` to the `text` column for train and val
    - Fit `TfidfVectorizer` on training text and `transform` validation text with the same vectorizer; fit `LabelEncoder` on training `sentiment` and `transform` validation labels with the same encoder
    - Fit `LinearSVC`, predict on validation features, and implement `evaluate(y_true, y_pred)` returning accuracy, balanced accuracy, and weighted precision/recall/F1 (`zero_division=0`)
    - Log metrics with correct `%`-style interpolation; persist all three artifacts with `joblib.dump` to `models/`
    - Treat this as the replacement for the defective `src/model_trainin.py`; do not import MLflow or use a `.keras` extension
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 3.10, 4.1, 4.2, 4.3, 2.1, 6.1, 6.3_

  - [ ]* 2.2 Write property test for vectorizer feature-space consistency
    - **Property 3: Vectorizer feature-space consistency**
    - **Validates: Requirements 3.3**

  - [ ]* 2.3 Write property test for LabelEncoder round-trip
    - **Property 4: LabelEncoder round-trip identity**
    - **Validates: Requirements 3.4, 4.2**

  - [ ]* 2.4 Write property test for evaluation metrics
    - **Property 5: Evaluation metrics are valid and prediction-derived**
    - **Validates: Requirements 3.6, 3.7, 4.1**

  - [ ]* 2.5 Write property test for artifact persistence round-trip
    - **Property 6: Artifact persistence round-trip fidelity**
    - **Validates: Requirements 3.9, 3.10, 4.3**

  - [ ]* 2.6 Write unit test for correct validation evaluation and no `.keras`
    - With `kagglehub`/NLTK stubbed and tiny synthetic frames, assert predictions are computed on validation features (val labels vs val predictions, not train vs val) and the persisted model path ends with `.joblib`
    - _Requirements: 4.1, 4.2, 4.3, 3.10_

- [ ] 3. Checkpoint - Ensure all library and training tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 4. Build `app.py` Streamlit multipage entry point
  - [x] 4.1 Implement `app.py` with cached loader and analyze flow
    - Define `BASE_DIR` and artifact paths; implement `@st.cache_resource load_artifacts()` returning `(model, tfidf, le)` or `None` when any artifact is missing
    - Implement `predict_sentiment(text, artifacts)` applying `clean_text` → `lemmatize_text` → `tfidf.transform` → `model.predict` → `le.inverse_transform`
    - Build `main()` with `st.text_area` input and an Analyze button; show a "run train.py" message when artifacts are missing, a warning prompt on empty/whitespace input (no prediction), and the predicted label otherwise
    - Do not import MLflow
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 6.2_

  - [ ]* 4.2 Write property test for inference label membership
    - **Property 7: Predicted label is always a known class**
    - **Validates: Requirements 5.3**

  - [ ]* 4.3 Write smoke tests for the Streamlit app
    - Use `streamlit.testing.v1.AppTest` to assert the text input + Analyze control render, the missing-artifact message appears when artifacts are absent, and empty input triggers a warning without prediction
    - _Requirements: 5.1, 5.4, 5.5_

- [ ] 5. Rewrite `pages/page1.py` as a Streamlit analysis page
  - [x] 5.1 Convert `pages/page1.py` to reuse `app.py` helpers
    - Remove the invalid `from src.model_trainin import model.predict`, the bare `@st.cache_resource`, and all `input(...)`/`print(...)` calls
    - Import `load_artifacts` and `predict_sentiment` from `app`; render text entry and results with Streamlit widgets, handling missing-artifact and empty-input cases
    - _Requirements: 5.6, 5.3, 5.4, 5.5_

  - [ ]* 5.2 Write smoke test for the analysis page
    - Use `AppTest` to confirm the page uses widgets (no CLI calls) and handles the missing-artifact branch
    - _Requirements: 5.6_

- [ ] 6. Decommission MLflow wiring
  - [x] 6.1 Mark `models/mlflow_tracking.py` as decommissioned and unreferenced
    - Add a module docstring noting it is decommissioned and not part of the pipeline; ensure nothing in `train.py`, `app.py`, or `pages/page1.py` imports it
    - _Requirements: 6.1, 6.2, 6.3_

  - [ ]* 6.2 Write unit test asserting no MLflow imports
    - Statically scan `train.py`, `app.py`, and `pages/page1.py` for any `mlflow` import and assert none exist
    - _Requirements: 6.1, 6.2_

- [ ] 7. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional test sub-tasks and can be skipped for a faster MVP.
- Each task references specific requirement sub-clauses for traceability.
- Property tests (Properties 1–7) validate universal correctness behaviors and are placed next to the code they cover; unit/smoke tests cover branches, side-effect absence, and the MLflow removal.
- Property test inputs use mocked/synthetic data so iterations stay cheap and avoid external downloads.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["1.2", "1.3", "1.4", "2.1", "4.1", "6.1"] },
    { "id": 2, "tasks": ["2.2", "2.3", "2.4", "2.5", "2.6", "4.2", "4.3", "5.1"] },
    { "id": 3, "tasks": ["5.2", "6.2"] }
  ]
}
```
