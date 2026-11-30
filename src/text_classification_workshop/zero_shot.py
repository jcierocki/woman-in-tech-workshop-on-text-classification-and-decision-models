"""Run a zero-shot classifier (states + question + options in, probabilities out) on a task."""

import re
import time
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from text_classification_workshop.data import Option, Task
from text_classification_workshop.metrics import softmax

type ZeroShotClassifier = Callable[[Sequence[str], list[Option], str], np.ndarray]


class ChatClassifier(Protocol):
    """A chat LLM used as a classifier. The notebook has one per backend: transformers, vllm-metal server, mlx-lm."""

    name: str

    def predict_proba(self, states: Sequence[str], options: list[Option], question: str) -> np.ndarray: ...


def predict_canonical(
    classifier: ZeroShotClassifier,
    states: Sequence[str],
    options: list[Option],
    question: str,
    perm: Sequence[int],
    batch_size: int = 16,
) -> np.ndarray:
    """Show the options in the order `perm`, and return the probabilities in the canonical label order."""
    shown_options = [options[i] for i in perm]
    probs = np.zeros((len(states), len(options)))
    for start in range(0, len(states), batch_size):
        batch_probs = np.asarray(classifier(states[start : start + batch_size], shown_options, question), dtype=float)
        batch_probs /= np.clip(batch_probs.sum(1, keepdims=True), 1e-12, None)
        probs[start : start + len(batch_probs), list(perm)] = batch_probs
    return probs


def run_zero_shot(
    classifier: ZeroShotClassifier,
    task: Task,
    states: Sequence[str],
    perm: Sequence[int] | None = None,
    options: list[Option] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One item per call, so the time per item is the batch=1 latency. Returns (probabilities, ms per item)."""
    perm = task["perm"] if perm is None else perm
    options = options or task["options"]
    probs, latencies_ms = [], []
    for state in states:
        start = time.perf_counter()
        probs.append(predict_canonical(classifier, [state], options, task["question"], perm, batch_size=1)[0])
        latencies_ms.append((time.perf_counter() - start) * 1000)
    return np.array(probs).reshape(len(states), len(options)), np.array(latencies_ms)


def timed_zero_shot(classifier: ZeroShotClassifier, task: Task, states: Sequence[str]) -> dict:
    start = time.time()
    probs, latencies_ms = run_zero_shot(classifier, task, states)
    p50_ms = float(np.percentile(latencies_ms, 50))
    print(f"   {task['name']}: {len(states)} test items in {time.time() - start:.0f} s (p50 {p50_ms:.0f} ms per item)")
    return {"probs": probs, "p50_ms": p50_ms}


def toy_decision(states: Sequence[str], options: list[Option], _question: str) -> np.ndarray:
    """A CPU stand-in for a decision model in results mode, so that the probes have data. Not a real model.

    Score = word overlap between the state and each option, plus a deliberate bias for the options shown first.
    """
    option_words = [_words(option["name"].replace("_", " ") + " " + option["description"]) for option in options]
    position_bias = 0.5 * np.linspace(1, 0, len(options))
    scores = [[len(_words(state) & words) for words in option_words] + position_bias for state in states]
    return softmax(np.array(scores) * 1.5)


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))
