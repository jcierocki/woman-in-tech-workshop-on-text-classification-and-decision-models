"""State of one notebook session: run mode, tasks and the scores of the live runs.

The notebook is one long script, so its helpers share this single state object instead of notebook globals.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray

from text_classification_workshop.config import LIMITS, RunLimits

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]


class Option(TypedDict):
    """One answer option of a zero-shot model: a name and a description."""

    name: str
    description: str


class Task(TypedDict):
    """One classification task: labels, zero-shot inputs, and the train / test splits."""

    labels: list[str]
    none_idx: int | None
    question: str
    options: list[Option]
    perm: list[int]  # the order in which the options are shown to zero-shot models
    train_states: list[str]  # model inputs as zero-shot models see them (JSON for spam, text for routing)
    train_text: list[str]  # flat text for TF-IDF and ModernBERT
    train_y: IntArray
    test_states: list[str]
    test_text: list[str]
    test_y: IntArray
    few_text: NotRequired[list[str]]
    few_y: NotRequired[IntArray]


@dataclass(slots=True)
class Session:
    """Mutable state of the running notebook."""

    seed: int = 0
    run_mode: str = "results"
    limits: RunLimits = LIMITS["results"]
    data_dir: Path = Path("workshop_data")
    tasks: dict[str, Task] = field(default_factory=dict)
    scores: dict[tuple[str, str], dict[str, float | int | str | None]] = field(default_factory=dict)
    probs: dict[tuple[str, str], FloatArray] = field(default_factory=dict)

    def get_task(self, name: str) -> Task:
        if name not in self.tasks:
            raise RuntimeError("The tasks are not loaded yet: run the data cells of section 2 first.")
        return self.tasks[name]


SESSION = Session()
