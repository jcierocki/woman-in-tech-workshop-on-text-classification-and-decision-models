"""Reference implementations of the TODOs (spoilers!).

The notebook uses them ONLY when a participant's TODO is not filled in (or raises), so that "Run all" works.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from sklearn.model_selection import StratifiedKFold

from text_classification_workshop.config import COSTS, LETTERS
from text_classification_workshop.metrics import ece_score
from text_classification_workshop.session import FloatArray, IntArray, Option
from text_classification_workshop.tfidf import tfidf_pipe


def ref_macro_f1(y_true: ArrayLike, y_pred: ArrayLike, n_classes: int) -> float:
    """TODO 3.1."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    f1 = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f1))


def ref_choose_C(  # noqa: N802 - C is the scikit-learn name
    texts: Sequence[str], y: ArrayLike, grid: Sequence[float], folds: int = 5
) -> tuple[float, dict[float, float]]:
    """TODO 3.2."""
    y = np.asarray(y)
    n_classes = int(y.max()) + 1
    scores = {}
    for c in grid:
        fold_scores = []
        for tr, va in StratifiedKFold(n_splits=folds, shuffle=True, random_state=0).split(texts, y):
            model = tfidf_pipe(c).fit([texts[i] for i in tr], y[tr])
            fold_scores.append(ref_macro_f1(y[va], model.predict([texts[i] for i in va]), n_classes))
        scores[c] = float(np.mean(fold_scores))
    return max(scores, key=lambda c: scores[c]), scores


def ref_softmax_probs(logits: ArrayLike) -> tuple[FloatArray, IntArray]:
    """TODO 4.2."""
    z = np.asarray(logits, float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    return p, p.argmax(axis=1)


def ref_flip_stats(p_fwd: ArrayLike, p_rev: ArrayLike) -> dict[str, float]:
    """TODO 5.1."""
    a, b = np.asarray(p_fwd), np.asarray(p_rev)
    flipped = a.argmax(1) != b.argmax(1)
    conf = a.max(1)
    return {
        "flip_rate": float(flipped.mean()),
        "conf_flipped": float(conf[flipped].mean()) if flipped.any() else float("nan"),
        "conf_stable": float(conf[~flipped].mean()) if (~flipped).any() else float("nan"),
    }


def ref_make_opaque(options: list[Option]) -> list[Option]:
    """TODO 5.2."""
    return [
        o if o["name"] == "none" else Option(name=f"agent_{i + 1:02d}", description=o["description"])
        for i, o in enumerate(options)
    ]


def ref_build_user_prompt(state: str, options: list[Option], question: str) -> str:
    """TODO 6.1. The measured reference runs used exactly this prompt."""
    opts = "\n".join(f"{LETTERS[i]}. {o['name']}: {o['description']}" for i, o in enumerate(options))
    return f"{question}\n\nOptions:\n{opts}\n\nInput:\n{state}\n\nAnswer with the single letter of the best option."


def ref_letter_probs(last_logits: ArrayLike, letter_ids: Sequence[int]) -> FloatArray:
    """TODO 6.2."""
    return ref_softmax_probs(np.asarray(last_logits)[:, list(letter_ids)])[0]


def ref_ece(probs: ArrayLike, y: ArrayLike, n_bins: int = 15) -> float:
    """TODO 7.1."""
    return ece_score(np.asarray(probs, float), np.asarray(y), n_bins)


def ref_policy_cost(probs: ArrayLike, y: ArrayLike, t: float) -> float:
    """TODO 7.2: mean cost per message of the policy "confidence < t -> human"."""
    probs = np.asarray(probs, float)
    conf, pred = probs.max(1), probs.argmax(1)
    auto = conf >= t
    cost = np.where(~auto, COSTS["handoff"], np.where(pred == np.asarray(y), COSTS["correct"], COSTS["wrong"]))
    return float(cost.mean())


def ref_best_threshold(val_probs: ArrayLike, val_y: ArrayLike, grid: Sequence[float] | np.ndarray) -> float:
    """TODO 7.2: the threshold with the lowest cost on the VALIDATION data."""
    return float(grid[int(np.argmin([ref_policy_cost(val_probs, val_y, t) for t in grid]))])
