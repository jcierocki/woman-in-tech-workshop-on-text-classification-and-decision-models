"""Reference answers of the TODOs (spoilers). The notebook uses them only when a TODO is not done or fails."""

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from text_classification_workshop.data import Option
from text_classification_workshop.reference_run import COSTS, LETTERS
from text_classification_workshop.tfidf import split_words


def reference_macro_f1(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> float:
    f1_per_class = []
    for c in range(n_classes):
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if p == c and t == c)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if p == c and t != c)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if p != c and t == c)
        f1_per_class.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return sum(f1_per_class) / n_classes


def reference_softmax_probs(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs, probs.argmax(axis=1)


def reference_flip_stats(p_fwd: np.ndarray, p_rev: np.ndarray) -> dict[str, float]:
    confidence_flipped, confidence_stable = [], []
    for forward, reverse in zip(p_fwd, p_rev, strict=True):
        confidence = max(forward)
        flipped = list(forward).index(confidence) != list(reverse).index(max(reverse))
        (confidence_flipped if flipped else confidence_stable).append(confidence)
    return {
        "flip_rate": len(confidence_flipped) / len(p_fwd),
        "conf_flipped": sum(confidence_flipped) / len(confidence_flipped) if confidence_flipped else float("nan"),
        "conf_stable": sum(confidence_stable) / len(confidence_stable) if confidence_stable else float("nan"),
    }


def reference_build_user_prompt(state: str, options: list[Option], question: str) -> str:
    lines = "\n".join(f"{LETTERS[i]}. {option['name']}: {option['description']}" for i, option in enumerate(options))
    return f"{question}\n\nOptions:\n{lines}\n\nInput:\n{state}\n\nAnswer with the single letter of the best option."


def reference_letter_probs(last_logits: np.ndarray, letter_ids: list[int]) -> np.ndarray:
    return reference_softmax_probs(np.array([[row[i] for i in letter_ids] for row in last_logits]))[0]


def reference_bin_stats(probs: np.ndarray, y: np.ndarray, low: float, high: float) -> tuple[int, float, float]:
    """The items whose confidence is in (low, high]: how many, the share that is correct, the mean confidence."""
    confidences, n_correct = [], 0
    for row, label in zip(probs, y, strict=True):
        confidence = max(row)
        if low < confidence <= high:
            confidences.append(confidence)
            n_correct += list(row).index(confidence) == label
    if not confidences:
        return 0, 0.0, 0.0
    return len(confidences), n_correct / len(confidences), sum(confidences) / len(confidences)


def reference_policy_cost(probs: np.ndarray, y: np.ndarray, t: float) -> float:
    """Mean cost per message when every message with confidence below the threshold `t` goes to a human."""
    total = 0.0
    for row, label in zip(probs, y, strict=True):
        confidence = max(row)
        if confidence < t:
            total += COSTS["handoff"]
        elif list(row).index(confidence) == label:
            total += COSTS["correct"]
        else:
            total += COSTS["wrong"]
    return total / len(y)


def reference_train_counts(texts: list[str], labels: list[int], n_classes: int) -> list[Counter[str]]:
    counts: list[Counter[str]] = [Counter() for _ in range(n_classes)]
    for text, label in zip(texts, labels, strict=True):
        counts[label].update(split_words(text))
    return counts


def reference_predict_label(counts: list[Counter[str]], text: str) -> int:
    vocabulary = {word for class_counts in counts for word in class_counts}
    words = [word for word in split_words(text) if word in vocabulary]  # a word that no class has seen says nothing
    best_label, best_score = 0, -math.inf
    for label, class_counts in enumerate(counts):
        total_words = sum(class_counts.values())
        score = sum(math.log((class_counts[word] + 1) / (total_words + len(vocabulary))) for word in words)
        if score > best_score:
            best_label, best_score = label, score
    return best_label
