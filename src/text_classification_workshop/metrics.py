"""Probability metrics: calibration, selective accuracy and temperature scaling."""

import itertools

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted: np.ndarray = logits - logits.max(axis=-1, keepdims=True)  # avoids overflow in exp
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Gap between confidence and accuracy, averaged over equal-width confidence bins (lo, hi]."""
    confidence = probs.max(1)
    correct: np.ndarray = (probs.argmax(1) == y).astype(float)
    error = 0.0
    for low, high in itertools.pairwise(np.linspace(0, 1, n_bins + 1)):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            error += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(error)


def selective_accuracy(probs: np.ndarray, y: np.ndarray, coverage: float = 0.8) -> float:
    """Accuracy on the `coverage` share of items with the highest confidence."""
    n_kept = max(1, int(len(y) * coverage))
    kept = np.argsort(-probs.max(1))[:n_kept]
    return float((probs.argmax(1)[kept] == y[kept]).mean())


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(np.log(np.clip(probs, 1e-12, 1.0)) / temperature)


def fit_temperature(probs: np.ndarray, y: np.ndarray) -> float:
    """The temperature in [0.5, 5.0] (step 0.1) with the lowest negative log-likelihood."""
    best_nll, best_temperature = np.inf, 1.0
    for temperature in np.arange(0.5, 5.01, 0.1):
        scaled = apply_temperature(probs, temperature)
        nll = -np.log(np.clip(scaled[np.arange(len(y)), y], 1e-12, 1)).mean()
        if nll < best_nll:
            best_nll, best_temperature = nll, float(temperature)
    return best_temperature
