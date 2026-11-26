import numpy as np
import pytest

from text_classification_workshop.metrics import apply_temp, ece_score, evaluate, fit_temp, sel_acc, softmax


def test_softmax_is_stable_for_large_logits_and_does_not_change_its_input() -> None:
    logits = np.array([[1000.0, 1001.0, 0.0]])
    original = logits.copy()

    probs = softmax(logits)

    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(1), 1)
    assert np.array_equal(logits, original)


def test_ece_is_zero_for_a_confident_model_that_is_always_right() -> None:
    y = np.array([0, 1, 2, 1])

    assert ece_score(np.eye(3)[y], y) == pytest.approx(0.0)


def test_ece_equals_the_confidence_gap_when_all_items_fall_in_one_bin() -> None:
    probs = np.array([[0.9, 0.1]] * 10)
    y = np.array([0] * 6 + [1] * 4)  # accuracy 0.6, confidence 0.9

    assert ece_score(probs, y) == pytest.approx(0.3)


def test_selective_accuracy_keeps_only_the_most_confident_items() -> None:
    probs = np.array([[0.99, 0.01], [0.9, 0.1], [0.6, 0.4], [0.55, 0.45]])
    y = np.array([0, 0, 1, 1])  # the two least confident items are wrong

    assert sel_acc(probs, y, coverage=0.5) == pytest.approx(1.0)
    assert sel_acc(probs, y, coverage=1.0) == pytest.approx(0.5)


def test_fit_temp_lowers_the_temperature_of_an_underconfident_model() -> None:
    y = np.arange(100) % 2
    probs = np.where(np.eye(2)[y] == 1, 0.6, 0.4)  # always right, but only 60% confident

    temperature = fit_temp(probs, y)

    assert temperature < 1.0
    assert apply_temp(probs, temperature).max(1).mean() > 0.6


def test_evaluate_reports_none_recall_and_precision_for_routing() -> None:
    probs = np.eye(3)[[0, 2, 2, 1]]
    y = np.array([0, 2, 1, 2])

    row = evaluate("route", "toy", probs, y, ["a", "b", "none"], none_idx=2)

    assert row["acc"] == pytest.approx(0.5)
    assert row["none_recall"] == pytest.approx(0.5)
    assert row["none_precision"] == pytest.approx(0.5)
