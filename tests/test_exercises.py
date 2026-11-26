"""The reference solutions must pass the self-checks that participants see, and the TODO guards must keep running."""

from collections.abc import Callable

import numpy as np
import pytest

from text_classification_workshop import checks, guards, solutions
from text_classification_workshop.session import Task
from text_classification_workshop.tasks import ref_subset_k


def _run_and_capture(capsys: pytest.CaptureFixture[str], run_check: Callable[[], None]) -> str:
    run_check()
    return capsys.readouterr().out


@pytest.mark.parametrize(
    "run_check",
    [
        lambda: checks.check_macro_f1(solutions.ref_macro_f1),
        lambda: checks.check_softmax(solutions.ref_softmax_probs),
        lambda: checks.check_flip(solutions.ref_flip_stats),
        lambda: checks.check_letter_probs(solutions.ref_letter_probs),
        lambda: checks.check_ece(solutions.ref_ece),
        lambda: checks.check_policy(solutions.ref_policy_cost, solutions.ref_best_threshold),
    ],
    ids=["3.1 macro-F1", "4.2 softmax", "5.1 flip", "6.2 letter probs", "7.1 ECE", "7.2 policy"],
)
def test_reference_solution_passes_its_self_check(
    capsys: pytest.CaptureFixture[str], run_check: Callable[[], None]
) -> None:
    out = _run_and_capture(capsys, run_check)

    assert "[ok]" in out
    assert "[check]" not in out


@pytest.mark.usefixtures("route_task")
@pytest.mark.parametrize(
    "run_check",
    [
        lambda: checks.check_subsets(ref_subset_k),
        lambda: checks.check_opaque(solutions.ref_make_opaque),
        lambda: checks.check_prompt(solutions.ref_build_user_prompt),
    ],
    ids=["4.1 subsets", "5.2 opaque names", "6.1 prompt"],
)
def test_reference_solution_passes_its_self_check_on_a_routing_task(
    capsys: pytest.CaptureFixture[str], run_check: Callable[[], None]
) -> None:
    out = _run_and_capture(capsys, run_check)

    assert "[ok]" in out
    assert "[check]" not in out


def test_wrong_macro_f1_gets_a_hint_instead_of_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    out = _run_and_capture(capsys, lambda: checks.check_macro_f1(lambda y, p, k: 0.5))  # noqa: ARG005

    assert "[check]" in out


def test_reference_choose_c_returns_one_score_per_value_of_the_grid() -> None:
    texts = [f"spam offer {i}" for i in range(20)] + [f"meeting notes {i}" for i in range(20)]
    y = np.array([1] * 20 + [0] * 20)

    best, scores = solutions.ref_choose_C(texts, y, grid=[0.1, 10], folds=2)

    assert set(scores) == {0.1, 10}
    assert best in scores


def test_reference_subsets_are_nested_and_contain_twice_k_none_items(route_task: Task) -> None:
    s8, s16 = ref_subset_k(route_task, 8), ref_subset_k(route_task, 16)

    assert set(s8) <= set(s16)
    assert int((route_task["train_y"][s8] == route_task["none_idx"]).sum()) == 16


def test_todo_uses_the_reference_once_the_participant_function_is_not_implemented(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def not_done(x: int) -> int:
        raise NotImplementedError

    wrapped = guards.todo("test.1", not_done, lambda x: x * 2)

    assert wrapped(3) == 6
    assert wrapped(4) == 8
    assert capsys.readouterr().out.count("[TODO test.1 not filled in]") == 1


def test_todo_keeps_the_participant_result_when_it_is_filled_in() -> None:
    assert guards.todo("test.2", lambda x: x + 1, lambda x: x * 2)(3) == 4


def test_need_replaces_an_ellipsis_with_the_fallback(capsys: pytest.CaptureFixture[str]) -> None:
    assert guards.need(..., "test.3", lambda: {"a": 1}) == {"a": 1}
    assert guards.need({"b": 2}, "test.3", {}) == {"b": 2}
    assert "[TODO test.3 not filled in]" in capsys.readouterr().out


def test_try_check_turns_not_implemented_into_a_note(capsys: pytest.CaptureFixture[str]) -> None:
    def unfinished() -> None:
        raise NotImplementedError

    guards.try_check("test.4", unfinished)

    assert "[TODO test.4] not implemented yet" in capsys.readouterr().out
