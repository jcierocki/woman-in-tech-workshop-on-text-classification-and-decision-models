"""The reference answers must pass the self-checks that participants see, and the fallback must keep "Run all" going."""

import inspect
from collections.abc import Callable
from types import EllipsisType

import numpy as np
import pytest

from text_classification_workshop import exercises, solutions
from text_classification_workshop.data import Task, reference_subset_k


@pytest.mark.parametrize(
    "run_check",
    [
        lambda: exercises.check_macro_f1(solutions.reference_macro_f1),
        lambda: exercises.check_flip(solutions.reference_flip_stats),
        lambda: exercises.check_letter_probs(solutions.reference_letter_probs),
        lambda: exercises.check_bin_stats(solutions.reference_bin_stats),
        lambda: exercises.check_policy_cost(solutions.reference_policy_cost),
    ],
    ids=["3.1 macro-F1", "5.1 flip", "6.2 letter probs", "7.1 bin stats", "7.2 cost"],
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
        lambda route: exercises.check_prompt(solutions.reference_build_user_prompt, route),
    ],
    ids=["4.1 subsets", "6.1 prompt"],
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

    assert len(checked) == 1
    assert inspect.unwrap(checked[0]) is unfinished  # the check gets a guarded copy of the function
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


type _Answer = EllipsisType | int | float | str | list | dict | tuple | np.ndarray | None


def _reference_answer(_x: int) -> _Answer:
    return 8


@pytest.mark.parametrize(
    "unfinished", [None, ..., [], {}, np.array([]), {"flip_rate": ...}, (..., 0.0, 0.0)], ids=lambda v: repr(v)[:20]
)
def test_fallback_is_used_when_the_stub_returns_nothing_or_dots(
    capsys: pytest.CaptureFixture[str], unfinished: _Answer
) -> None:
    @exercises.with_reference_fallback("t.2", _reference_answer)
    def stub(_x: int) -> _Answer:
        return unfinished

    assert stub(4) == 8
    assert "not implemented yet" in capsys.readouterr().out


@pytest.mark.parametrize("finished", [0, 0.0, "", (0, 0.0, 0.0), np.zeros(3), {"a": 0.0}], ids=repr)
def test_a_finished_answer_is_never_replaced_by_the_reference(finished: _Answer) -> None:
    @exercises.with_reference_fallback("t.3", _reference_answer)
    def answer(_x: int) -> _Answer:
        return finished

    assert answer(4) is finished
