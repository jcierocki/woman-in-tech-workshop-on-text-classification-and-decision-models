"""Reference answers of the TODOs (spoilers). The notebook uses them only when a TODO is not done or fails."""

from collections.abc import Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold

from text_classification_workshop.config import COSTS, LETTERS
from text_classification_workshop.data import Option
from text_classification_workshop.tfidf import tfidf_pipe


def reference_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1_per_class = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        f1_per_class.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f1_per_class))


def reference_choose_c(texts: list[str], y: np.ndarray, grid: Sequence[float], folds: int = 5) -> tuple[float, dict]:
    n_classes = int(y.max()) + 1
    scores = {}
    for c in grid:
        fold_scores = []
        for train_idx, val_idx in StratifiedKFold(n_splits=folds, shuffle=True, random_state=0).split(texts, y):
            model = tfidf_pipe(c).fit([texts[i] for i in train_idx], y[train_idx])
            predicted = model.predict([texts[i] for i in val_idx])
            fold_scores.append(reference_macro_f1(y[val_idx], predicted, n_classes))
        scores[c] = float(np.mean(fold_scores))
    return max(scores, key=lambda c: scores[c]), scores


def reference_softmax_probs(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs, probs.argmax(axis=1)


def reference_flip_stats(p_forward: np.ndarray, p_reversed: np.ndarray) -> dict[str, float]:
    flipped = p_forward.argmax(1) != p_reversed.argmax(1)
    confidence = p_forward.max(1)
    return {
        "flip_rate": float(flipped.mean()),
        "conf_flipped": float(confidence[flipped].mean()) if flipped.any() else float("nan"),
        "conf_stable": float(confidence[~flipped].mean()) if (~flipped).any() else float("nan"),
    }


def reference_make_opaque(options: list[Option]) -> list[Option]:
    return [
        option if option["name"] == "none" else Option(name=f"agent_{i + 1:02d}", description=option["description"])
        for i, option in enumerate(options)
    ]


def reference_build_user_prompt(state: str, options: list[Option], question: str) -> str:
    lines = "\n".join(f"{LETTERS[i]}. {option['name']}: {option['description']}" for i, option in enumerate(options))
    return f"{question}\n\nOptions:\n{lines}\n\nInput:\n{state}\n\nAnswer with the single letter of the best option."


def reference_letter_probs(last_logits: np.ndarray, letter_ids: Sequence[int]) -> np.ndarray:
    return reference_softmax_probs(last_logits[:, list(letter_ids)])[0]


def reference_policy_cost(probs: np.ndarray, y: np.ndarray, threshold: float) -> float:
    """Mean cost per message when every message with confidence below `threshold` goes to a human."""
    to_human = probs.max(1) < threshold
    correct = probs.argmax(1) == y
    costs = np.where(to_human, COSTS["handoff"], np.where(correct, COSTS["correct"], COSTS["wrong"]))
    return float(costs.mean())


def reference_best_threshold(val_probs: np.ndarray, val_y: np.ndarray, grid: np.ndarray) -> float:
    return float(grid[int(np.argmin([reference_policy_cost(val_probs, val_y, t) for t in grid]))])
