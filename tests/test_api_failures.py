from collections.abc import Sequence
from dataclasses import dataclass

import litellm
import numpy as np
import pytest

from text_classification_workshop import model_server
from text_classification_workshop.data import Option, Task
from text_classification_workshop.model_server import SkippedRequests
from text_classification_workshop.scoreboard import Scoreboard
from text_classification_workshop.zero_shot import timed_zero_shot


def _connection_error() -> litellm.exceptions.APIConnectionError:
    return litellm.exceptions.APIConnectionError(message="no network", llm_provider="gemini", model="m")


@pytest.fixture(autouse=True)
def no_retry_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_server, "_RETRY_WAITS_S", (0.0, 0.0))


@dataclass(slots=True, frozen=True)
class _FakeResponse:
    answers: dict[str, str]

    def model_dump(self) -> dict[str, dict[str, str]]:
        return {"answers": self.answers}


def _ask_with_errors(monkeypatch: pytest.MonkeyPatch, errors: list[Exception]) -> list[int]:
    """Let litellm.systemone raise `errors` one by one, then answer. Returns the list that counts the calls."""
    calls = []

    def systemone(**_kwargs: str) -> _FakeResponse:
        calls.append(1)
        if errors:
            raise errors.pop(0)
        return _FakeResponse({"q": "answer"})

    monkeypatch.setattr(litellm, "systemone", systemone)
    return calls


def test_a_temporary_error_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _ask_with_errors(monkeypatch, [_connection_error(), _connection_error()])

    assert model_server.ask_decision_model({"model": "m"}, "state", {}) == {"q": "answer"}
    assert len(calls) == 3


def test_the_error_of_the_last_attempt_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    _ask_with_errors(monkeypatch, [_connection_error() for _ in range(3)])

    with pytest.raises(litellm.exceptions.APIConnectionError):
        model_server.ask_decision_model({"model": "m"}, "state", {})


def test_a_permanent_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _ask_with_errors(monkeypatch, [ValueError("bad request")])

    with pytest.raises(ValueError, match="bad request"):
        model_server.ask_decision_model({"model": "m"}, "state", {})
    assert len(calls) == 1


def test_too_many_failures_in_a_row_stop_the_step() -> None:
    skipped = SkippedRequests(max_in_a_row=2)
    skipped.skip_item(0, _connection_error())
    skipped.reset_failures_in_a_row()
    skipped.skip_item(5, _connection_error())

    with pytest.raises(litellm.exceptions.APIConnectionError):
        skipped.skip_item(6, _connection_error())
    assert skipped.items == [0, 5, 6]


def test_a_failed_item_is_left_out_of_the_scores(route_task: Task) -> None:
    states = route_task["test_states"][:4]
    true_labels = route_task["test_y"][:4]

    calls = iter(range(len(states)))

    def classifier(_batch: Sequence[str], options: list[Option], _question: str) -> np.ndarray:
        item = next(calls)  # one item per call
        if item == 1:
            raise _connection_error()
        shown_names = [option["name"] for option in options]
        return np.eye(len(options))[[shown_names.index(route_task["labels"][true_labels[item]])]]

    run = timed_zero_shot(classifier, route_task, states, SkippedRequests())
    board = Scoreboard()
    board.add(route_task, "perfect but one", run["probs"], 0, item_idx=run["item_idx"])

    assert list(run["item_idx"]) == [0, 2, 3]
    assert board.rows["route", "perfect but one"]["n"] == 3
    assert board.rows["route", "perfect but one"]["acc"] == pytest.approx(1.0)
