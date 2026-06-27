# Requirements Document

## Introduction

This feature refactors an existing Twitter entity sentiment analysis project into a clean, reproducible structure. It separates reusable text preprocessing and data loading from one-time model training, replaces buggy training code with a correct training script that persists artifacts, and provides a Streamlit application that loads those artifacts to predict sentiment for user-entered text. The implementation is dependency-light: MLflow is removed and metrics are emitted to the console and a log file. Technologies are Python, Streamlit, scikit-learn, and NLTK, using the Kaggle dataset `jp797498e/twitter-entity-sentiment-analysis` (files `twitter_training.csv` and `twitter_validation.csv` with columns `tweet_id`, `topic`, `sentiment`, `text`).

## Glossary

- **DataLoader**: The module `src/dataloader.py` that provides reusable text preprocessing helpers and dataset loading functions without performing training at import time.
- **Preprocessing_Helpers**: The functions `clean_text`, `remove_stopword`, `get_wordnet_pos`, and `lemmatize_text` exported by the DataLoader.
- **Train_Script**: The script `train.py` that loads data, fits the model artifacts, evaluates on the validation set, and persists artifacts.
- **Model_Artifacts**: The persisted objects consisting of the trained LinearSVC model, the fitted TfidfVectorizer, and the fitted LabelEncoder, stored in the `models/` directory via joblib.
- **Streamlit_App**: The multipage Streamlit application entry point `app.py`.
- **Analysis_Page**: The Streamlit page `pages/page1.py` converted from command-line input/output to Streamlit widgets.
- **Logger**: The configured logger from `logs/logger.py` that writes to console and the log file.
- **Vectorizer**: The TfidfVectorizer fitted on training text.
- **LabelEncoder**: The scikit-learn LabelEncoder fitted on training sentiment labels.
- **Validation_Set**: The data loaded from `twitter_validation.csv`.
- **Training_Set**: The data loaded from `twitter_training.csv`.

## Requirements

### Requirement 1

**User Story:** As a developer, I want preprocessing and data loading to be reusable without triggering training, so that I can import helpers in multiple modules without side effects.

#### Acceptance Criteria

1. WHEN the DataLoader module is imported, THE DataLoader SHALL expose `clean_text`, `remove_stopword`, `get_wordnet_pos`, and `lemmatize_text` without executing model training.
2. WHEN the DataLoader module is imported, THE DataLoader SHALL NOT read dataset CSV files or apply preprocessing to a DataFrame at import time.
3. WHERE NLTK corpora are required by the Preprocessing_Helpers, THE DataLoader SHALL ensure the required corpora are available before the helpers are used.
4. WHEN `clean_text` receives a text value, THE DataLoader SHALL return a lowercased string with URLs, mentions, hashtags, and non-alphabetic characters removed and whitespace normalized.
5. WHEN `lemmatize_text` receives a cleaned text value, THE DataLoader SHALL return the text with each word lemmatized using its part-of-speech tag.
6. THE DataLoader SHALL provide a data loading function that accepts the Kaggle dataset path and returns the Training_Set and Validation_Set as DataFrames with columns `tweet_id`, `topic`, `sentiment`, and `text`.

### Requirement 2

**User Story:** As a developer, I want all logging calls to use correct interpolation, so that log messages render accurately.

#### Acceptance Criteria

1. WHEN the Logger records a message that includes variable values, THE Logger SHALL format the message using %-style arguments or f-strings rather than passing multiple positional objects.
2. THE Logger SHALL write each log record to both the console and the log file at `logs/app.log`.

### Requirement 3

**User Story:** As a data scientist, I want a dedicated training script that trains once and persists artifacts, so that the application can load a trained model without retraining.

#### Acceptance Criteria

1. WHEN the Train_Script runs, THE Train_Script SHALL download the Kaggle dataset `jp797498e/twitter-entity-sentiment-analysis` and load the Training_Set and Validation_Set with columns `tweet_id`, `topic`, `sentiment`, and `text`.
2. WHEN the Train_Script processes text, THE Train_Script SHALL apply `clean_text` and `lemmatize_text` to the `text` column of the Training_Set and the Validation_Set.
3. WHEN the Train_Script vectorizes text, THE Train_Script SHALL fit the Vectorizer on the Training_Set text and transform the Validation_Set text with the same fitted Vectorizer.
4. WHEN the Train_Script encodes labels, THE Train_Script SHALL fit the LabelEncoder on the Training_Set `sentiment` values and transform the Validation_Set `sentiment` values with the same fitted LabelEncoder.
5. WHEN the Train_Script trains the model, THE Train_Script SHALL fit a LinearSVC classifier on the vectorized Training_Set features and encoded Training_Set labels.
6. WHEN the Train_Script evaluates the model, THE Train_Script SHALL generate predictions on the transformed Validation_Set features and compare those predictions against the encoded Validation_Set labels.
7. WHEN the Train_Script computes evaluation metrics, THE Train_Script SHALL compute accuracy, balanced accuracy, and weighted precision, weighted recall, and weighted F1 score using the Validation_Set predictions and Validation_Set labels.
8. WHEN the Train_Script finishes evaluation, THE Train_Script SHALL log the computed metrics to the console and the log file using correct interpolation.
9. WHEN the Train_Script persists results, THE Train_Script SHALL save the trained model, the fitted Vectorizer, and the fitted LabelEncoder to the `models/` directory using joblib.
10. THE Train_Script SHALL save the trained scikit-learn model in a joblib artifact format and SHALL NOT save it with a `.keras` extension.

### Requirement 4

**User Story:** As a maintainer, I want the broken training module bugs resolved, so that the codebase no longer contains the previous defects.

#### Acceptance Criteria

1. THE Train_Script SHALL replace the defective `recall_score` invocation in the previous training code with a syntactically valid weighted `recall_score` call evaluated on Validation_Set predictions and Validation_Set labels.
2. THE Train_Script SHALL compute every evaluation metric by comparing Validation_Set predictions against Validation_Set labels rather than comparing training labels against validation labels.
3. WHERE the previous code persisted the model with a `.keras` extension, THE Train_Script SHALL persist the model as a joblib artifact instead.

### Requirement 5

**User Story:** As an end user, I want a Streamlit app where I can type text and get a predicted sentiment, so that I can analyze sentiment interactively.

#### Acceptance Criteria

1. THE Streamlit_App SHALL provide a multipage entry point `app.py` containing a text input widget and an Analyze action control.
2. WHEN the Streamlit_App loads the Model_Artifacts, THE Streamlit_App SHALL load the trained model, the Vectorizer, and the LabelEncoder from the `models/` directory using a cached resource so that the artifacts load once per session.
3. WHEN a user submits non-empty text through the Analyze action, THE Streamlit_App SHALL apply `clean_text` and `lemmatize_text` to the submitted text, transform it with the loaded Vectorizer, predict with the loaded model, and display the predicted sentiment mapped back to its original label using `LabelEncoder.inverse_transform`.
4. IF a user submits the Analyze action with empty text, THEN THE Streamlit_App SHALL display a prompt requesting text input and SHALL NOT attempt prediction.
5. IF the Model_Artifacts are not present in the `models/` directory, THEN THE Streamlit_App SHALL display a message indicating that training must be run before prediction.
6. THE Analysis_Page SHALL use Streamlit widgets for text entry and result display instead of command-line `input` and `print` calls.

### Requirement 6

**User Story:** As a maintainer, I want MLflow removed from the project, so that the project stays dependency-light.

#### Acceptance Criteria

1. THE Train_Script SHALL NOT import or call any MLflow functionality.
2. THE Streamlit_App SHALL NOT import or call any MLflow functionality.
3. WHERE MLflow tracking wiring previously existed, THE Train_Script SHALL emit metrics to the console and the log file in place of MLflow logging.
