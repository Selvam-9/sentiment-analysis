# Twitter Sentiment Analysis

A Streamlit web app that predicts the sentiment of text using a TF-IDF + LinearSVC
model trained on the [Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis)
dataset.

## Features

- Clean, reusable text preprocessing (cleaning, stopword removal, lemmatization)
- One-time training script that persists the model, vectorizer, and label encoder
- Multipage Streamlit UI:
  - **Home** — model status and validation performance (accuracy, balanced accuracy, weighted F1)
  - **Sentiment Analysis** — type text and get a predicted sentiment
- Lightweight dependencies (no MLflow / Keras); metrics logged to console and `logs/app.log`

## Project structure

```
.
├── app.py                 # Streamlit home page + shared loader/predict helpers
├── train.py               # Train the model and persist artifacts to models/
├── pages/
│   └── page1.py           # Sentiment Analysis page
├── src/
│   └── dataloader.py      # Preprocessing helpers + data loading (no import side effects)
├── models/                # Saved artifacts (sentiment_model.joblib, tfidf.joblib, label_encoder.joblib, metrics.json)
├── logs/
│   └── logger.py          # Console + file logger
├── requirements.txt
└── README.md
```

## Setup

```bash
# 1. (optional) create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 2. install dependencies
pip install -r requirements.txt
```

> The training script downloads the dataset via `kagglehub`, which requires
> Kaggle credentials configured on your machine.

## Usage

### 1. Train the model

```bash
python train.py
```

This downloads the dataset, trains the model, prints validation metrics, and saves
the artifacts (`sentiment_model.joblib`, `tfidf.joblib`, `label_encoder.joblib`,
`metrics.json`) into the `models/` directory.

### 2. Launch the app

```bash
streamlit run app.py
```

Open the **Sentiment Analysis** page from the sidebar, enter some text, and click
**Analyze** to see the predicted sentiment.

## Notes

- Model artifacts and logs are git-ignored; regenerate them by running `python train.py`.
- The model classifies sentiment into the dataset's classes (e.g. Positive, Negative, Neutral, Irrelevant).
