"""The reference answers must pass the self-checks that participants see, and the fallback must keep "Run all" going."""

from collections.abc import Callable

import numpy as np
import pytest

from text_classification_workshop import exercises, solutions
from text_classification_workshop.data import Task, reference_subset_k
from text_classification_workshop.metrics import expected_calibration_error


@pytest.mark.parametrize(
    "run_check",
    [
        lambda: exercises.check_macro_f1(solutions.reference_macro_f1),
        lambda: exercises.check_softmax(solutions.reference_softmax_probs),
        lambda: exercises.check_flip(solutions.reference_flip_stats),
        lambda: exercises.check_letter_probs(solutions.reference_letter_probs),
        lambda: exercises.check_ece(expected_calibration_error),
        lambda: exercises.check_policy_cost(solutions.reference_policy_cost),
        lambda: exercises.check_best_threshold(solutions.reference_best_threshold),
    ],
    ids=["3.1 macro-F1", "4.2 softmax", "5.1 flip", "6.2 letter probs", "7.1 ECE", "7.2 cost", "7.2 threshold"],
)
def test_reference_answer_passes_its_self_check(
    capsys: pytest.CaptureFixture[str], run_check: Callable[[], None]
) -> None:
    run_check()
    out = capsys.readouterr().out

    assert "[ok]" in out
    assert "[check]" not in out


@pytest.mark.parametrize(
    "run_check",
    [
        lambda route: exercises.check_subsets(reference_subset_k, route),
        lambda route: exercises.check_opaque(solutions.reference_make_opaque, route["options"]),
        lambda route: exercises.check_prompt(solutions.reference_build_user_prompt, route),
    ],
    ids=["4.1 subsets", "5.2 opaque names", "6.1 prompt"],
)
def test_reference_answer_passes_its_self_check_on_a_routing_task(
    capsys: pytest.CaptureFixture[str], route_task: Task, run_check: Callable[[Task], None]
) -> None:
    run_check(route_task)
    out = capsys.readouterr().out

    assert "[ok]" in out
    assert "[check]" not in out


def test_wrong_macro_f1_gets_a_hint(capsys: pytest.CaptureFixture[str]) -> None:
    exercises.check_macro_f1(lambda *_: 0.5)

    assert "[check]" in capsys.readouterr().out


def test_reference_choose_c_returns_one_score_per_value_of_the_grid() -> None:
    texts = [f"spam offer {i}" for i in range(20)] + [f"meeting notes {i}" for i in range(20)]
    y = np.array([1] * 20 + [0] * 20)

    best, scores = solutions.reference_choose_c(texts, y, grid=[0.1, 10], folds=2)

    assert set(scores) == {0.1, 10}
    assert best in scores


def _double(x: int) -> int:
    return 2 * x


def test_fallback_uses_the_reference_and_reports_it_once(capsys: pytest.CaptureFixture[str]) -> None:
    @exercises.with_reference_fallback("t.1", _double)
    def double(x: int) -> int:
        raise NotImplementedError

    assert [double(3), double(4)] == [6, 8]
    assert capsys.readouterr().out.count("[TODO t.1] your function is not implemented yet") == 1


def test_fallback_keeps_the_participant_result() -> None:
    @exercises.with_reference_fallback("t.2", _double)
    def add_one(x: int) -> int:
        return x + 1

    assert add_one(3) == 4


def test_fallback_runs_the_check_on_the_participant_function_when_the_cell_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    checked: list[Callable[[int], int]] = []

    def unfinished(x: int) -> int:
        raise NotImplementedError

    exercises.with_reference_fallback("t.3", _double, check=checked.append)(unfinished)

    assert checked == [unfinished]
    assert capsys.readouterr().out == ""


def test_fallback_reports_an_unfinished_function_found_by_the_check(capsys: pytest.CaptureFixture[str]) -> None:
    def check(function: Callable[[int], int]) -> None:
        function(1)

    @exercises.with_reference_fallback("t.4", _double, check=check)
    def unfinished(x: int) -> int:
        raise NotImplementedError

    assert "[TODO t.4] not implemented yet" in capsys.readouterr().out


def test_value_or_placeholder_replaces_only_an_unfilled_value(capsys: pytest.CaptureFixture[str]) -> None:
    assert exercises.value_or_placeholder(..., "t.5", placeholder={"a": 1}) == {"a": 1}
    assert exercises.value_or_placeholder({"b": 2}, "t.5", placeholder={}) == {"b": 2}
    assert capsys.readouterr().out.count("[TODO t.5 not filled in]") == 1
