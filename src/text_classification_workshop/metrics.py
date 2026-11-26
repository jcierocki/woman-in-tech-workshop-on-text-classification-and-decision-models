"""Metrics used in every section: calibration, selective accuracy, temperature scaling, evaluation rows."""

import itertools
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import f1_score

from text_classification_workshop.session import FloatArray


def softmax(z: ArrayLike, axis: int = -1) -> FloatArray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=axis, keepdims=True)  # not in place: z may be the caller's array
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def ece_score(probs: ArrayLike, y: ArrayLike, n_bins: int = 15) -> float:
    """Expected calibration error with `n_bins` equal-width confidence bins (lo, hi]."""
    probs, y = np.asarray(probs, dtype=np.float64), np.asarray(y)
    conf = probs.max(1)
    acc = (probs.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in itertools.pairwise(bins):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def sel_acc(probs: ArrayLike, y: ArrayLike, coverage: float = 0.8) -> float:
    """Selective accuracy: the accuracy on the `coverage` share of items with the highest confidence."""
    probs, y = np.asarray(probs, dtype=np.float64), np.asarray(y)
    k = max(1, int(len(y) * coverage))
    idx = np.argsort(-probs.max(1))[:k]
    return float((probs.argmax(1)[idx] == y[idx]).mean())


def apply_temp(probs: ArrayLike, temperature: float) -> FloatArray:
    return softmax(np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)) / temperature)


def fit_temp(probs: ArrayLike, y: ArrayLike) -> float:
    """The temperature in [0.5, 5.0] (step 0.1) with the lowest negative log-likelihood on (probs, y)."""
    y = np.asarray(y)
    best_nll, best_t = 1e9, 1.0
    for t in np.arange(0.5, 5.01, 0.1):
        p = apply_temp(probs, t)
        nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def evaluate(
    task: str, model: str, probs: ArrayLike, y: ArrayLike, labels: Sequence[str], none_idx: int | None = None
) -> dict[str, float | int | str | None]:
    """One scoreboard row: accuracy, macro-F1, ECE, selective accuracy and, for routing, `none` recall / precision."""
    probs, y = np.asarray(probs, dtype=np.float64), np.asarray(y)
    pred = probs.argmax(1)
    row: dict[str, float | int | str | None] = {
        "task": task,
        "model": model,
        "n": len(y),
        "acc": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(len(labels))), zero_division=0)),
        "ece": ece_score(probs, y),
        "sel_acc80": sel_acc(probs, y),
    }
    if none_idx is not None:
        is_none, says_none = y == none_idx, pred == none_idx
        row["none_recall"] = float((pred[is_none] == none_idx).mean()) if is_none.any() else None
        row["none_precision"] = float((y[says_none] == none_idx).mean()) if says_none.any() else None
    return row
