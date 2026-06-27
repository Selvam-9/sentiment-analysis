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
