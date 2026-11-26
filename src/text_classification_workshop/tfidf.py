"""TF-IDF + logistic regression: the baseline every bigger model has to beat (bag of word n-grams, CPU, seconds)."""

import time
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from text_classification_workshop.runtime import time_single


def tfidf_pipe(C: float = 10) -> Pipeline:  # noqa: N803 - C is the scikit-learn name
    """Word 1-2-grams with sublinear TF, then logistic regression with inverse regularisation strength C."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=200000),
        LogisticRegression(max_iter=1000, C=C),
    )


def tfidf_fit_predict(
    train_text: Sequence[str],
    train_y: ArrayLike,
    test_text: Sequence[str],
    n_classes: int,
    C: float = 10,  # noqa: N803 - C is the scikit-learn name
    extra_texts: Sequence[str] | None = None,
) -> dict:
    """Fit on the training texts.

    Returns:
        dict(probs=test probabilities (n_test, n_classes), val=probabilities for `extra_texts` or None,
        train_s=fit time in seconds, p50_ms=batch=1 latency).
    """
    pipe = tfidf_pipe(C)
    t0 = time.time()
    pipe.fit(list(train_text), np.asarray(train_y))
    fit_s = time.time() - t0

    def predict(texts: Sequence[str]) -> np.ndarray:
        p = np.zeros((len(texts), n_classes))
        p[:, pipe.classes_] = pipe.predict_proba(list(texts))
        return p

    p50, _ = time_single(pipe.predict_proba, test_text)
    return {
        "probs": predict(test_text),
        "val": predict(extra_texts) if extra_texts is not None else None,
        "train_s": fit_s,
        "p50_ms": p50,
    }
