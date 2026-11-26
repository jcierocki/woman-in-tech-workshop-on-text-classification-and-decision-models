"""Static reference results, live scores of this session, and the scoreboard table."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from text_classification_workshop.metrics import evaluate
from text_classification_workshop.session import SESSION

type Row = dict[str, float | int | str | None]

# Static reference results: full test sets, free Colab T4.
# order_flip / opaque_acc: on the first 100 test items. Laya: static row only, there is no Laya code in the notebook.
STATIC: dict[tuple[str, str], Row] = {
    ("spam", "TF-IDF + LR"): {
        "n_train": 1000, "n": 400, "acc": 0.875, "macro_f1": 0.724, "ece": 0.090, "sel_acc80": 0.950, "p50_ms": 1.8,
    },
    ("route", "TF-IDF + LR (3010 labels)"): {
        "n_train": 3010, "n": 500, "acc": 0.836, "macro_f1": 0.842, "ece": 0.135, "sel_acc80": 0.920,
        "none_recall": 0.74, "none_precision": 0.881, "p50_ms": 1.7,
    },
    ("route", "TF-IDF + LR (176 labels)"): {
        "n_train": 176, "n": 500, "acc": 0.546, "macro_f1": 0.539, "ece": 0.285, "sel_acc80": 0.612,
        "none_recall": 0.59, "none_precision": 0.578, "p50_ms": 4.3,
    },
    ("spam", "ModernBERT (1000 labels)"): {
        "n_train": 1000, "n": 400, "acc": 0.930, "macro_f1": 0.837, "ece": 0.053, "sel_acc80": 0.978, "p50_ms": 25.0,
    },
    ("route", "ModernBERT (3010 labels)"): {
        "n_train": 3010, "n": 500, "acc": 0.866, "macro_f1": 0.874, "ece": 0.075, "sel_acc80": 0.955,
        "none_recall": 0.72, "none_precision": 0.973, "p50_ms": 21.5,
    },
    ("route", "ModernBERT (176 labels, train_few)"): {
        "n_train": 176, "n": 500, "acc": 0.558, "macro_f1": 0.566, "ece": 0.179, "sel_acc80": 0.608,
        "none_recall": 0.44, "none_precision": 0.657, "p50_ms": 21.8,
    },
    ("spam", "Kai 0.6B (zero-shot)"): {
        "n_train": 0, "n": 400, "acc": 0.855, "macro_f1": 0.685, "ece": 0.202, "sel_acc80": 0.881, "p50_ms": 183.2,
        "order_flip": 0.06, "opaque_acc": 0.80,
    },
    ("route", "Kai 0.6B (zero-shot)"): {
        "n_train": 0, "n": 500, "acc": 0.720, "macro_f1": 0.733, "ece": 0.137, "sel_acc80": 0.785,
        "none_recall": 0.43, "none_precision": 0.956, "p50_ms": 772.0, "order_flip": 0.12, "opaque_acc": 0.71,
    },
    ("spam", "Laya 421M (zero-shot)"): {
        "n_train": 0, "n": 400, "acc": 0.968, "macro_f1": 0.916, "ece": 0.092, "sel_acc80": 0.991, "p50_ms": 47.4,
        "order_flip": 0.01,
    },
    ("route", "Laya 421M (zero-shot)"): {
        "n_train": 0, "n": 500, "acc": 0.288, "macro_f1": 0.227, "ece": 0.298, "sel_acc80": 0.325,
        "none_recall": 0.44, "none_precision": 0.233, "p50_ms": 53.4, "order_flip": 0.68,
    },
}  # fmt: skip

# Full-test-set metrics of Qwen3.5 (results mode shows this row). None = "not measured yet".
# e.g. {"spam": {"acc": ..., "macro_f1": ..., "ece": ..., "sel_acc80": ..., "p50_ms": ..., "order_flip": ..., "n": 400}}
QWEN35_STATIC: dict[str, Row | None] = {"spam": None, "route": None}
for _task_name, _row in QWEN35_STATIC.items():
    STATIC[_task_name, "Qwen3.5 (zero-shot)"] = (
        {**_row, "n_train": 0} if _row else {"n_train": 0, "note": "PLACEHOLDER: not measured yet"}
    )

# Our reference T4 runs (same code, seed 0): a second check that the data are the reference data.
KNOWN_TFIDF_ACC = {"spam.full": 0.875, "route.full": 0.836, "route.few": 0.546}

DEFAULT_COLUMNS = (
    "task", "model", "n_train", "n", "acc", "macro_f1", "ece", "sel_acc80", "none_recall", "none_precision",
    "p50_ms", "order_flip", "source",
)  # fmt: skip


def static(task: str, model: str, key: str = "acc") -> float | None:
    value = STATIC.get((task, model), {}).get(key)
    return float(value) if isinstance(value, int | float) else None


def get_static_float(task: str, model: str, key: str = "acc") -> float:
    """Like `static`, but the value must exist."""
    value = static(task, model, key)
    if value is None:
        raise KeyError(f"no static {key} for {task} / {model}")
    return value


def add_score(
    task_name: str,
    model: str,
    probs: ArrayLike | None,
    n_train: int,
    source: str = "live",
    **extra: float | str | None,
) -> Row | None:
    """Score the test probabilities of a live run and keep them in the session.

    Returns:
        The scoreboard row, or None when `probs` is None.
    """
    if probs is None:
        return None
    task = SESSION.get_task(task_name)
    probs = np.asarray(probs, float)
    row = evaluate(task_name, model, probs, task["test_y"][: len(probs)], task["labels"], task["none_idx"])
    row.update(n_train=n_train, source=source, **{k: v for k, v in extra.items() if v is not None})
    SESSION.scores[task_name, model] = row
    SESSION.probs[task_name, model] = probs
    return row


def _matches(model: str, models: Sequence[str] | None) -> bool:
    return models is None or any(s in model for s in models)


def scoreboard(
    task: str | None = None,
    cols: Sequence[str] | None = None,
    with_static: bool = False,
    models: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Show the live scores of this session (and optionally the static reference rows) as one table.

    Returns:
        The table.
    """
    rows = [r for (t, m), r in SESSION.scores.items() if task in {None, t} and _matches(m, models)]
    if with_static:
        rows += [
            {"task": t, "model": m, "source": "reference (static)", **r}
            for (t, m), r in STATIC.items()
            if task in {None, t} and _matches(m, models)
        ]
    df = pd.DataFrame(rows)
    if df.empty:
        print("(no results yet)")
        return df
    cols = cols or DEFAULT_COLUMNS
    df = df.sort_values([c for c in ("task", "n_train") if c in df.columns], kind="stable")
    df = df[[c for c in cols if c in df.columns]]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        display_table(df)
    return df


def display_table(df: pd.DataFrame) -> None:
    """Rich table in a notebook, plain text elsewhere."""
    try:
        from IPython.display import display  # noqa: PLC0415 - IPython exists only inside a notebook
    except ImportError:
        print(df.to_string(index=False))
        return
    display(df)


def check_tfidf(got: dict[str, float]) -> None:
    """Same code and seed must give the reference TF-IDF accuracies."""
    for k, v in got.items():
        same = abs(v - KNOWN_TFIDF_ACC[k]) < 5e-4  # noqa: PLR2004
        print(
            f"TF-IDF {k:<10} acc {v:.3f} | reference run {KNOWN_TFIDF_ACC[k]:.3f} | {'same' if same else 'DIFFERENT'}"
        )
        if not same:
            print(
                "   WARNING: same code and seed should give the same accuracy: "
                "the data probably differ from the reference."
            )
