"""The Laya decision model (ModernBERT-large encoder + decision head) as a zero-shot classifier.

Two runtimes give the same answers: the official `laya` package (PyTorch: CUDA on Colab, or the CPU) and a Core ML
export on the GPU of an Apple Silicon Mac (`laya_coreml.py`). `load_laya_classifier` picks one for the platform.
"""

import json
import platform
import sys
from collections.abc import Sequence
from enum import StrEnum, auto
from pathlib import Path
from typing import Any, Protocol, TypedDict

import numpy as np

from text_classification_workshop.config import LAYA_COREML_COMPUTE_UNITS, LAYA_HEAD_MAX_LEN, LAYA_MAX_LEN, LAYA_REPO
from text_classification_workshop.data import Option
from text_classification_workshop.metrics import softmax
from text_classification_workshop.reference_run import MODEL_REVISIONS

CHOICE_QTYPE = 0  # `laya.common.QTYPES["choice"]`
_OPTION_COUNT_BUCKETS = ((2, "2"), (5, "3-5"), (10, "6-10"))  # `laya.common.temp_bucket`, then "11+"


class LayaBackend(StrEnum):
    PACKAGE = auto()  # the official `laya` package on PyTorch
    COREML = auto()  # a Core ML export, Apple Silicon only


class LayaTemperatures(TypedDict):
    """The calibration of a checkpoint, as `Agent` applies it after clamping: one value per question type,
    and values per (question type, option count) bucket that override them."""

    temperature: list[float]
    temperature_by_options: dict[str, float]


def select_laya_backend() -> LayaBackend:
    """Core ML on an Apple Silicon Mac (less memory, about 2 times faster than PyTorch MPS), the package elsewhere."""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return LayaBackend.COREML
    return LayaBackend.PACKAGE


def to_laya_question(question: str, options: list[Option]) -> dict[str, Any]:
    """A choice question in the format of `Agent.system_one`, which types it as `dict[str, Any]`.
    An option without a description is shown as its name only."""
    return {"type": "choice", "instructions": question, "criteria": {o["name"]: o["description"] for o in options}}


def get_choice_temperature(temperatures: LayaTemperatures, num_options: int) -> float:
    """The same bucket choice as `laya.common.temp_bucket`."""
    size = next((name for limit, name in _OPTION_COUNT_BUCKETS if num_options <= limit), "11+")
    return temperatures["temperature_by_options"].get(f"choice:{size}", temperatures["temperature"][CHOICE_QTYPE])


def apply_temperature_to_logits(logits: np.ndarray, temperatures: LayaTemperatures) -> np.ndarray:
    return softmax(logits[None, :] / get_choice_temperature(temperatures, len(logits)))[0]


def save_temperatures(temperatures: LayaTemperatures, path: Path) -> None:
    path.write_text(json.dumps(temperatures, indent=2))


def load_temperatures(path: Path) -> LayaTemperatures:
    return json.loads(path.read_text())


class LayaClassifier(Protocol):
    """A Laya runtime. Calling it has the `ZeroShotClassifier` signature: probabilities in the order of `options`."""

    name: str

    def __call__(self, states: Sequence[str], options: list[Option], question: str) -> np.ndarray: ...


class LayaPackageClassifier:
    """The official `laya` package end to end: tokenization, PyTorch forward pass and temperature."""

    def __init__(
        self, device: str | None = None, max_len: int = LAYA_MAX_LEN, head_max_len: int = LAYA_HEAD_MAX_LEN
    ) -> None:
        from laya.agent import Agent  # optional dependency (`gpu` extra)

        self._agent = Agent(LAYA_REPO, revision=MODEL_REVISIONS[LAYA_REPO], device=device)
        self.name = f"Laya (laya package, {self._agent.device})"
        self._max_len, self._head_max_len = max_len, head_max_len
        print(f"loaded {LAYA_REPO} with the laya package on {self._agent.device}")

    def __call__(self, states: Sequence[str], options: list[Option], question: str) -> np.ndarray:
        questions = {"q": to_laya_question(question, options)}
        rows = []
        for state in states:
            answers = self._agent.system_one(state, questions, max_len=self._max_len, head_max_len=self._head_max_len)
            probabilities = answers["answers"]["q"]["probabilities"]
            rows.append([probabilities[o["name"]] for o in options])
        return np.array(rows)


def load_laya_classifier(backend: LayaBackend | None = None) -> LayaClassifier:
    """The Laya runtime for this platform: Core ML on the GPU of an Apple Silicon Mac, the `laya` package elsewhere."""
    if (backend or select_laya_backend()) == LayaBackend.COREML:
        from text_classification_workshop.laya_coreml import LayaCoreMLClassifier  # Apple Silicon only

        return LayaCoreMLClassifier(compute_units=LAYA_COREML_COMPUTE_UNITS)
    return LayaPackageClassifier()
