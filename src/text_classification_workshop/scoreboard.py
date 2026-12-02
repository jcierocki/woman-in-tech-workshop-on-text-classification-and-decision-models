"""The scoreboard: metrics of the live runs of this session, next to the reference results of our T4 runs."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import resources

import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.metrics import f1_score

from text_classification_workshop.data import Task
from text_classification_workshop.metrics import expected_calibration_error, selective_accuracy

type Row = dict[str, float | int | str | None]

D3_ZERO_SHOT = "D3 lite 0.85B (zero-shot)"
LAYA_ZERO_SHOT = "Laya 421M (zero-shot)"
GEMINI_DECISION_ZERO_SHOT = "Gemini Decision 1 (zero-shot)"  # hosted API, live rows only
GEMINI_CHAT_ZERO_SHOT = "Gemini 3.5 Flash Lite (zero-shot, labels only)"  # hosted API, live rows only
_SAME_ACCURACY_TOLERANCE = 5e-4  # the reference accuracies are rounded to 3 decimals
DEFAULT_COLUMNS = (
    "task", "model", "n_train", "n", "acc", "macro_f1", "ece", "sel_acc80", "none_recall", "none_precision",
    "p50_ms", "order_flip", "source",
)  # fmt: skip

# Full test sets, free Colab T4, except the D3 rows (an Apple Silicon run, BF16 weights). order_flip and opaque_acc:
# first 100 test items. Laya has no code in the notebook.
with resources.files("text_classification_workshop.resources").joinpath("reference_results.csv").open() as _file:
    REFERENCE_RESULTS = pd.read_csv(_file).assign(source="reference")


def get_reference_metric(task_name: str, model: str, metric: str = "acc") -> float:
    """A metric of our reference runs, or NaN when it was not measured."""
    rows = REFERENCE_RESULTS[(REFERENCE_RESULTS.task == task_name) & (REFERENCE_RESULTS.model == model)]
    return float(rows[metric].iloc[0]) if not rows.empty else float("nan")


@dataclass(slots=True)
class Scoreboard:
    rows: dict[tuple[str, str], Row] = field(default_factory=dict)
    probabilities: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)

    def add(
        self,
        task: Task,
        model: str,
        probs: np.ndarray,
        n_train: int,
        source: str = "live",
        item_idx: np.ndarray | None = None,
        **extra: float | str | None,
    ) -> None:
        """Score the test probabilities of a live run. `probs` may cover only the first test items, or the test items
        at the positions `item_idx` (a hosted API step that skipped some items)."""
        y = _get_test_labels(task, len(probs), item_idx)
        self.add_labels(task, model, probs.argmax(1), n_train, source, item_idx, **extra)
        self.rows[task["name"], model] |= {
            "ece": expected_calibration_error(probs, y),
            "sel_acc80": selective_accuracy(probs, y),
        }
        self.probabilities[task["name"], model] = probs

    def add_labels(
        self,
        task: Task,
        model: str,
        predictions: np.ndarray,
        n_train: int,
        source: str = "live",
        item_idx: np.ndarray | None = None,
        **extra: float | str | None,
    ) -> None:
        """Score the predicted labels of a model that gives no probabilities: no ECE and no selective accuracy.
        A prediction of -1 means "no valid answer" and counts as wrong. `item_idx`: see `add`."""
        y = _get_test_labels(task, len(predictions), item_idx)
        row: Row = {
            "task": task["name"],
            "model": model,
            "n_train": n_train,
            "n": len(y),
            "acc": float((predictions == y).mean()),
            "macro_f1": float(
                f1_score(y, predictions, average="macro", labels=list(range(len(task["labels"]))), zero_division=0)
            ),
            "source": source,
        }
        if (none_idx := task["none_idx"]) is not None:
            is_none, predicted_none = y == none_idx, predictions == none_idx
            row["none_recall"] = float((predictions[is_none] == none_idx).mean()) if is_none.any() else None
            row["none_precision"] = float((y[predicted_none] == none_idx).mean()) if predicted_none.any() else None
        row.update({name: value for name, value in extra.items() if value is not None})
        self.rows[task["name"], model] = row

    def set_metric(self, task_name: str, model: str, metric: str, value: float) -> None:
        if (task_name, model) in self.rows:
            self.rows[task_name, model][metric] = value

    def show(
        self,
        task_name: str | None = None,
        columns: Sequence[str] = DEFAULT_COLUMNS,
        with_reference: bool = False,
        models: Sequence[str] | None = None,
    ) -> None:
        """Display the live rows (and the reference rows). `models` keeps the rows whose name contains one of them."""
        frames = [pd.DataFrame(list(self.rows.values()))] if self.rows else []
        if with_reference:
            frames.append(REFERENCE_RESULTS)
        table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["task", "model"])
        if task_name is not None:
            table = table[table.task == task_name]
        if models is not None:
            table = table[table.model.str.contains("|".join(map(re.escape, models)))]
        if table.empty:
            print("(no results yet)")
            return
        table = table.sort_values(["task", "n_train"], kind="stable")
        visible_columns = [c for c in columns if c in table.columns and table[c].notna().any()]
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
            display(table[visible_columns].reset_index(drop=True))

    def get_best_accuracy(self, task_name: str) -> float:
        """The best accuracy on a task, live or reference."""
        accuracies = REFERENCE_RESULTS[REFERENCE_RESULTS.task == task_name].acc.dropna().tolist()
        for (task, _), row in self.rows.items():
            if task == task_name and isinstance(accuracy := row.get("acc"), float):
                accuracies.append(accuracy)
        return max(accuracies)


def _get_test_labels(task: Task, n: int, item_idx: np.ndarray | None) -> np.ndarray:
    return task["test_y"][:n] if item_idx is None else task["test_y"][item_idx]


def check_tfidf_reproduces_reference(board: Scoreboard) -> None:
    """Same code and seed must give the reference TF-IDF accuracies: a second check that the data are the same."""
    for task_name, model in (
        ("spam", "TF-IDF + LR"),
        ("route", "TF-IDF + LR (3010 labels)"),
        ("route", "TF-IDF + LR (176 labels)"),
    ):
        found, expected = board.rows[task_name, model]["acc"], get_reference_metric(task_name, model)
        same = isinstance(found, float) and abs(found - expected) < _SAME_ACCURACY_TOLERANCE
        print(f"TF-IDF {model:<26} acc {found:.3f} | reference run {expected:.3f} | {'same' if same else 'DIFFERENT'}")
        if not same:
            print(
                "   WARNING: same code and seed should give the same accuracy: "
                "the data probably differ from the reference."
            )
