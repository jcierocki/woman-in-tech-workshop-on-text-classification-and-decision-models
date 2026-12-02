"""TF-IDF + logistic regression: the baseline every bigger model has to beat."""

import re
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from text_classification_workshop.gpu import measure_latency_ms


def split_words(text: str) -> list[str]:
    """The lower-case words of a text. Used by the naive Bayes classifier that the participants write."""
    return re.findall(r"\w+", text.lower())


def tfidf_pipe(c: float = 10) -> Pipeline:
    """Word 1-2-grams with sublinear TF, then logistic regression with inverse regularisation strength `c`."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=200000),
        LogisticRegression(max_iter=1000, C=c),
    )


def tfidf_fit_predict(
    train_text: list[str],
    train_y: np.ndarray,
    test_text: list[str],
    n_classes: int,
    c: float = 10,
    extra_texts: list[str] | None = None,
) -> dict:
    """Fit on the training texts. Returns test probabilities, probabilities for `extra_texts` and timings."""
    pipe = tfidf_pipe(c)
    start = time.time()
    pipe.fit(train_text, train_y)
    train_s = time.time() - start

    def predict_all_classes(texts: list[str]) -> np.ndarray:
        probs = np.zeros((len(texts), n_classes))
        probs[:, pipe.classes_] = pipe.predict_proba(texts)  # a small subset may miss some classes
        return probs

    p50_ms, _ = measure_latency_ms(pipe.predict_proba, test_text)
    return {
        "probs": predict_all_classes(test_text),
        "val": predict_all_classes(extra_texts) if extra_texts is not None else None,
        "train_s": train_s,
        "p50_ms": p50_ms,
    }
