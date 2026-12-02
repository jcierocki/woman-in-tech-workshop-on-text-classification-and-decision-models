import math

import numpy as np
import pytest

from text_classification_workshop.data import Task
from text_classification_workshop.scoreboard import D3_ZERO_SHOT, Scoreboard, get_reference_metric


def test_add_scores_routing_with_none_recall_and_precision(route_task: Task) -> None:
    board = Scoreboard()
    y = route_task["test_y"]
    always_none = np.eye(len(route_task["labels"]))[np.full(len(y), route_task["none_idx"])]

    board.add(route_task, "always none", always_none, n_train=0, p50_ms=1.0)

    row = board.rows["route", "always none"]
    assert row["acc"] == pytest.approx(1 / 21)
    assert row["none_recall"] == pytest.approx(1.0)
    assert row["none_precision"] == pytest.approx(1 / 21)
    assert row["p50_ms"] == 1.0


def test_reference_metric_returns_the_measured_value() -> None:
    assert get_reference_metric("route", D3_ZERO_SHOT) == pytest.approx(0.828)


def test_reference_metric_is_nan_when_it_was_not_measured() -> None:
    assert math.isnan(get_reference_metric("route", "Qwen3.5 (zero-shot)", "ece"))
    assert math.isnan(get_reference_metric("route", "no such model"))


def test_best_accuracy_includes_live_and_reference_rows(route_task: Task) -> None:
    board = Scoreboard()
    perfect = np.eye(len(route_task["labels"]))[route_task["test_y"]]
    reference_best = Scoreboard().get_best_accuracy("route")

    board.add(route_task, "perfect", perfect, n_train=0)

    assert reference_best == pytest.approx(0.866)
    assert board.get_best_accuracy("route") == pytest.approx(1.0)


def test_show_filters_by_task_and_model(route_task: Task, capsys: pytest.CaptureFixture[str]) -> None:
    board = Scoreboard()
    board.add(route_task, "perfect", np.eye(len(route_task["labels"]))[route_task["test_y"]], n_train=0)

    board.show("route", models=["perfect"])
    board.show("spam")

    out = capsys.readouterr().out
    assert "perfect" in out
    assert "(no results yet)" in out


def test_label_only_rows_have_accuracy_but_no_probability_metrics(route_task: Task) -> None:
    board = Scoreboard()
    y = route_task["test_y"]
    predictions = y.copy()
    predictions[0] = -1  # no valid answer: it counts as wrong

    board.add_labels(route_task, "labels only", predictions, n_train=0, p50_ms=5.0)

    row = board.rows["route", "labels only"]
    assert row["acc"] == pytest.approx(1 - 1 / len(y))
    assert "ece" not in row
    assert "sel_acc80" not in row
    assert ("route", "labels only") not in board.probabilities
