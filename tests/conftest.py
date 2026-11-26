from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from text_classification_workshop.session import SESSION, Option, Task

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
N_AGENTS = 20
ITEMS_PER_AGENT = 40
NONE_ITEMS = 80


def build_route_task() -> Task:
    """A small synthetic routing task with the shape of the real one: 20 agents + `none`, shuffled training order."""
    labels = [f"intent_{c:02d}" for c in range(N_AGENTS)] + ["none"]
    none_idx = len(labels) - 1
    rng = np.random.RandomState(0)
    train_y = rng.permutation(np.repeat(np.arange(N_AGENTS), ITEMS_PER_AGENT).tolist() + [none_idx] * NONE_ITEMS)
    test_y = rng.permutation(np.repeat(np.arange(len(labels)), 5))
    options = [Option(name=n, description=f"Handles customer requests about {n.replace('_', ' ')}.") for n in labels]
    return Task(
        labels=labels,
        none_idx=none_idx,
        question="Which agent should handle this customer message? Choose 'none' if no agent fits.",
        options=options,
        perm=[int(p) for p in rng.permutation(len(labels))],
        train_states=[f"message about intent {y}" for y in train_y],
        train_text=[f"message about intent {y}" for y in train_y],
        train_y=train_y,
        test_states=[f"message about intent {y}" for y in test_y],
        test_text=[f"message about intent {y}" for y in test_y],
        test_y=test_y,
    )


@pytest.fixture
def route_task() -> Iterator[Task]:
    """Put a synthetic routing task into the session for the duration of one test."""
    previous = dict(SESSION.tasks)
    task = build_route_task()
    SESSION.tasks = {"route": task}
    yield task
    SESSION.tasks = previous


@pytest.fixture
def run_from_repository_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPOSITORY_ROOT)
