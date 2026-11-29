from pathlib import Path

import numpy as np
import pytest

from text_classification_workshop.data import Option, Task

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def route_task() -> Task:
    """A small synthetic routing task with the shape of the real one: 20 agents + `none`, in a shuffled order."""
    labels = [f"intent_{c:02d}" for c in range(20)] + ["none"]
    none_idx = len(labels) - 1
    rng = np.random.RandomState(0)
    train_y = rng.permutation(np.repeat(np.arange(20), 40).tolist() + [none_idx] * 80)
    test_y = rng.permutation(np.repeat(np.arange(len(labels)), 5))
    return Task(
        name="route",
        labels=labels,
        none_idx=none_idx,
        question="Which agent should handle this customer message? Choose 'none' if no agent fits.",
        options=[Option(name=n, description=f"Handles customer requests about {n.replace('_', ' ')}.") for n in labels],
        perm=[int(p) for p in rng.permutation(len(labels))],
        train_states=[f"message about intent {y}" for y in train_y],
        train_text=[f"message about intent {y}" for y in train_y],
        train_y=train_y,
        test_states=[f"message about intent {y}" for y in test_y],
        test_text=[f"message about intent {y}" for y in test_y],
        test_y=test_y,
    )


@pytest.fixture
def run_from_repository_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPOSITORY_ROOT)
