"""Tables and summaries around the TODOs of each notebook section. Plumbing: the teaching code is in the notebook."""

import inspect
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from types import EllipsisType
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from text_classification_workshop.data import Task, select_validation_items
from text_classification_workshop.exercises import print_check_result, value_or_placeholder
from text_classification_workshop.metrics import apply_temperature, expected_calibration_error, fit_temperature
from text_classification_workshop.plots import plot_reliability, plot_threshold_costs
from text_classification_workshop.reference_run import CURVE_K, THRESHOLD_GRID, VAL_K
from text_classification_workshop.scoreboard import (
    D3_ZERO_SHOT,
    GEMINI_CHAT_ZERO_SHOT,
    GEMINI_DECISION_ZERO_SHOT,
    LAYA_ZERO_SHOT,
    Scoreboard,
    check_tfidf_reproduces_reference,
    get_reference_metric,
)
from text_classification_workshop.tfidf import tfidf_fit_predict

type FlipStats = Callable[[np.ndarray, np.ndarray], dict[str, float]]

_MIN_SHARED_VALIDATION_ITEMS = 30  # fewer items cannot choose a cascade threshold
_QWEN_COLUMNS = (
    "task", "model", "n", "acc", "macro_f1", "ece", "ms_per_item", "p50_ms", "order_flip", "note", "source",
)  # fmt: skip
_CALIBRATION_COLUMNS = (
    "model", "n_train", "n", "acc", "ece", "sel_acc80", "none_recall", "none_precision", "p50_ms", "source",
)  # fmt: skip


def show_code(*functions: Callable[..., Any]) -> None:
    """Show the source of package functions, so that participants can read them. Plain text, not the highlighted HTML
    of IPython's `Code`: in the dark theme of Colab that HTML shows light text on a light background."""
    print("\n\n".join(map(inspect.getsource, functions)))


def show_training_examples(spam: Task, route: Task) -> None:
    for label in (0, 1):
        i = int(np.where(spam["train_y"] == label)[0][0])
        print(f"=== spam task, label {spam['labels'][label]}, as the model sees it (JSON) ===")
        print(spam["train_states"][i][:400], "\n")
    print("=== routing: the options a zero-shot model gets (name + description), first 4 of 21 ===")
    for option in route["options"][:4]:
        print("-", option["name"], ":", option["description"][:150])
    print("- ...\n-", route["options"][-1]["name"], ":", route["options"][-1]["description"])
    print("\nmost confusable agent pairs (cross-validation errors of a TF-IDF model on Banking77 train):")
    for _, a, b in route.get("confusable_pairs", [])[:5]:
        print(f"   {a:<38} <-> {b}")
    none_examples = [route["train_text"][i] for i in np.where(route["train_y"] == route["none_idx"])[0][:3]]
    print("\n`none` training examples:", none_examples)


def show_always_ham(macro_f1: Callable[[np.ndarray, np.ndarray, int], float], spam: Task) -> None:
    y = spam["test_y"]
    always_ham = np.zeros(len(y), int)
    print(
        f"always 'ham' on the spam test set: accuracy {(always_ham == y).mean():.3f} | "
        f"macro-F1 {macro_f1(y, always_ham, 2):.3f}"
    )


def show_tfidf_reference(tfidf_runs: Mapping[str, dict], tasks: Mapping[str, Task], board: Scoreboard) -> None:
    for task_name, model, run_name, n_train in (
        ("spam", "TF-IDF + LR", "spam.full", 1000),
        ("route", "TF-IDF + LR (3010 labels)", "route.full", 3010),
        ("route", "TF-IDF + LR (176 labels)", "route.few", 176),
    ):
        run = tfidf_runs[run_name]
        board.add(tasks[task_name], model, run["probs"], n_train, p50_ms=run["p50_ms"])
    check_tfidf_reproduces_reference(board)
    board.show(columns=["task", "model", "n_train", "acc", "macro_f1", "p50_ms", "source"])


def show_cv(choose_c: Callable[..., tuple[float, dict]], spam: Task, grid: Sequence[float]) -> float:
    """Choose C by cross-validation on TRAIN, then report the test macro-F1 once."""
    start = time.time()
    best_c, scores = choose_c(spam["train_text"], spam["train_y"], grid)
    print(
        f"cross-validated macro-F1 on TRAIN ({time.time() - start:.0f} s):", {c: round(s, 4) for c, s in scores.items()}
    )
    print_check_result(
        best_c in grid and set(scores) == set(grid),
        f"best C = {best_c}, one score per C",
        "return (best_C, {C: score}) for every C in the grid",
    )
    probs = tfidf_fit_predict(spam["train_text"], spam["train_y"], spam["test_text"], 2, c=best_c)["probs"]
    test_macro_f1 = f1_score(spam["test_y"], probs.argmax(1), average="macro")
    reference = get_reference_metric("spam", "TF-IDF + LR", "macro_f1")
    print(f"chosen C = {best_c} -> test macro-F1 {test_macro_f1:.3f} (reported once; C=10 reference: {reference:.3f})")
    return best_c


def run_tfidf_curve(
    subset_k: Callable[[Task, int], np.ndarray], route: Task, board: Scoreboard, val_n: int
) -> tuple[dict[int, float], dict[int, dict]]:
    """TF-IDF at every k of the label curve, plus validation predictions for section 7 (k=8 and k=VAL_K)."""
    curve, runs_with_validation = {}, {}
    for k in CURVE_K:
        subset_idx = np.asarray(subset_k(route, k))
        val_idx = select_validation_items(route, val_n, exclude=subset_idx) if k in {8, VAL_K} else None
        run = tfidf_fit_predict(
            [route["train_text"][i] for i in subset_idx], route["train_y"][subset_idx], route["test_text"], 21,
            extra_texts=[route["train_text"][i] for i in val_idx] if val_idx is not None else None,
        )  # fmt: skip
        curve[k] = float((run["probs"].argmax(1) == route["test_y"]).mean())
        if val_idx is not None:
            runs_with_validation[k] = {**run, "val_idx": val_idx}
        if k == VAL_K:
            board.add(route, f"TF-IDF + LR k={k}", run["probs"], len(subset_idx), p50_ms=run["p50_ms"])
        print(f"TF-IDF k={k:3d}: test acc {curve[k]:.3f} (fit {run['train_s']:.1f} s)")
    return curve, runs_with_validation


def show_d3_input(route: Task) -> None:
    print("QUESTION:", route["question"])
    for option in [route["options"][i] for i in route["perm"]][:3]:
        print("OPTION  ", option["name"], "->", option["description"][:120])
    print(
        "... (21 options in a fixed shuffled order) | STATE = the customer message, e.g.:", repr(route["train_text"][0])
    )


def show_d3(d3_run: Mapping[str, Any], tasks: Mapping[str, Task], board: Scoreboard) -> None:
    for task_name in ("spam", "route"):
        if task_name in d3_run:
            board.add(tasks[task_name], D3_ZERO_SHOT, d3_run[task_name]["probs"], 0, p50_ms=d3_run[task_name]["p50_ms"])
    board.show(
        columns=["task", "model", "n_train", "n", "acc", "macro_f1", "p50_ms", "source"],
        with_reference=True,
        models=["D3", "Laya"],
    )


def show_gemini_decision(run: Mapping[str, Any], tasks: Mapping[str, Task], board: Scoreboard) -> None:
    for task_name in ("spam", "route"):
        if task_name in run:
            board.add(
                tasks[task_name], GEMINI_DECISION_ZERO_SHOT, run[task_name]["probs"], 0, p50_ms=run[task_name]["p50_ms"]
            )
    board.show(
        columns=["task", "model", "n_train", "n", "acc", "macro_f1", "ece", "p50_ms", "source"],
        with_reference=True,
        models=["D3", "Gemini Decision", "Laya"],
    )


def show_gemini_chat(run: Mapping[str, Any], tasks: Mapping[str, Task], board: Scoreboard) -> None:
    """Label-only rows: the model returns no probabilities, so there is no ECE and no selective accuracy."""
    for task_name in ("spam", "route"):
        if task_name in run:
            board.add_labels(
                tasks[task_name], GEMINI_CHAT_ZERO_SHOT, run[task_name]["labels"], 0, p50_ms=run[task_name]["p50_ms"]
            )
            print(f"   {task_name}: {run[task_name]['n_invalid']} answers were not a valid option letter")
    board.show(
        columns=["task", "model", "n_train", "n", "acc", "macro_f1", "ece", "p50_ms", "source"],
        with_reference=True,
        models=["Qwen", "Gemini", "D3"],
    )


def show_flip(flips: Mapping[str, tuple[np.ndarray, np.ndarray]], flip_stats: FlipStats, board: Scoreboard) -> None:
    """`flips`: task -> (probabilities with the options in normal order, in reversed order)."""
    for task_name, (p_forward, p_reversed) in flips.items():
        stats = flip_stats(p_forward, p_reversed)
        board.set_metric(task_name, D3_ZERO_SHOT, "order_flip", stats["flip_rate"])
        print(
            f"{task_name:<18} order flip {stats['flip_rate']:.2f} on {len(p_forward)} items | mean confidence: "
            f"flipped {stats['conf_flipped']:.2f} vs stable {stats['conf_stable']:.2f}"
        )
    print(
        "reference (first 100 items): "
        f"D3 routing {get_reference_metric('route', D3_ZERO_SHOT, 'order_flip'):.2f}, "
        f"spam {get_reference_metric('spam', D3_ZERO_SHOT, 'order_flip'):.2f} | "
        f"Laya routing {get_reference_metric('route', LAYA_ZERO_SHOT, 'order_flip'):.2f}, "
        f"spam {get_reference_metric('spam', LAYA_ZERO_SHOT, 'order_flip'):.2f}"
    )


def show_none_description(
    probs_original: np.ndarray, probs_mine: np.ndarray, y: np.ndarray, route: Task, model: str
) -> None:
    """Compare the original `none` description with yours on validation messages (never on test)."""
    for name, probs in (("original description", probs_original), ("your description", probs_mine)):
        predictions = probs.argmax(1)
        is_none = y == route["none_idx"]
        print(
            f"{model}, {name:<20}: accuracy {(predictions == y).mean():.2f} | `none` recall "
            f"{(predictions[is_none] == route['none_idx']).mean():.2f} | says `none` for "
            f"{100 * (predictions == route['none_idx']).mean():.0f}% of the {len(y)} validation messages "
            f"(true share: {100 * is_none.mean():.0f}%)"
        )
    print("small sample: a hint, not a measurement. If you keep rewriting until this goes up, you tune on validation.")


def run_naive_bayes_curve(
    subset_k: Callable[[Task, int], np.ndarray],
    train_counts: Callable[[list[str], list[int], int], list[Counter[str]]],
    predict_label: Callable[[list[Counter[str]], str], int],
    route: Task,
) -> dict[int, float]:
    """Naive Bayes on the routing label curve: train on k examples per agent, report the test accuracy."""
    curve = {}
    for k in CURVE_K:
        indices = subset_k(route, k)
        counts = train_counts(
            [route["train_text"][i] for i in indices], [int(route["train_y"][i]) for i in indices], len(route["labels"])
        )
        predictions = [predict_label(counts, text) for text in route["test_text"]]
        curve[k] = float(sum(p == y for p, y in zip(predictions, route["test_y"], strict=True)) / len(predictions))
        print(f"naive Bayes, k={k:3d}: test acc {curve[k]:.3f}")
    return curve


def show_qwen(qwen_run: Mapping[str, Any], flip_stats: FlipStats, tasks: Mapping[str, Task], board: Scoreboard) -> None:
    for task_name in ("spam", "route"):
        if task_name not in qwen_run:
            continue
        run = qwen_run[task_name]
        order_flip = flip_stats(run["probs"][: len(run["rev"])], run["rev"])["flip_rate"] if "rev" in run else None
        board.add(
            tasks[task_name], "Qwen3.5 (zero-shot)", run["probs"], 0,
            source=f"live ({qwen_run['name']})", ms_per_item=run["ms"], order_flip=order_flip,
        )  # fmt: skip
    board.show(columns=_QWEN_COLUMNS, with_reference=True, models=["Qwen", "D3"])


@dataclass(slots=True, frozen=True)
class ValidationPredictions:
    """One model's predictions on the common validation set of section 7, and on test."""

    val_probs: np.ndarray
    val_y: np.ndarray
    val_idx: np.ndarray
    test_probs: np.ndarray


def collect_validation_predictions(
    tfidf_runs: Mapping[int, dict], modernbert_runs: Mapping[int, dict | None], d3_run: Mapping[str, Any], route: Task
) -> dict[str, ValidationPredictions]:
    def from_run(val_probs: np.ndarray, val_idx: np.ndarray, test_probs: np.ndarray) -> ValidationPredictions:
        return ValidationPredictions(val_probs, route["train_y"][val_idx], val_idx, test_probs)

    tfidf = tfidf_runs[VAL_K]
    predictions = {f"TF-IDF k={VAL_K}": from_run(tfidf["val"], tfidf["val_idx"], tfidf["probs"])}
    modernbert = modernbert_runs.get(VAL_K)
    if modernbert is not None and modernbert.get("val") is not None:
        predictions[f"ModernBERT k={VAL_K}"] = from_run(modernbert["val"], modernbert["val_idx"], modernbert["probs"])
    if d3_run.get("val") is not None:
        predictions[D3_ZERO_SHOT] = from_run(d3_run["val"], d3_run["val_idx"], d3_run["route"]["probs"])
    for model, prediction in predictions.items():
        print(
            f"{model:<22} validation: {len(prediction.val_y):4d} training items | "
            f"test: {len(prediction.test_probs)} items"
        )
    if len(predictions) == 1:
        print("(results mode or no live GPU models: the TODOs of section 7 run on TF-IDF alone)")
    return predictions


def show_calibration(ece: Callable[[np.ndarray, np.ndarray, int], float], board: Scoreboard, route: Task) -> None:
    items = [
        (model, probs, route["test_y"][: len(probs)])
        for (task_name, model), probs in board.probabilities.items()
        if task_name == "route" and any(key in model for key in ("3010", "k=150", "k=32", "D3", "Qwen"))
    ]
    plot_reliability(items, ece)
    board.show("route", columns=_CALIBRATION_COLUMNS, with_reference=True)


def show_thresholds(
    validation: Mapping[str, ValidationPredictions],
    policy_cost: Callable[[np.ndarray, np.ndarray, float], float],
    best_threshold: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    route: Task,
) -> dict[str, float]:
    """Choose one threshold per model on VALIDATION, then evaluate it once on test."""
    thresholds = {model: best_threshold(p.val_probs, p.val_y, THRESHOLD_GRID) for model, p in validation.items()}
    plot_threshold_costs({model: (p.val_probs, p.val_y) for model, p in validation.items()}, policy_cost, thresholds)
    rows = []
    for model, prediction in validation.items():
        y = route["test_y"][: len(prediction.test_probs)]
        for policy, threshold in (("always answer", 0.0), ("threshold from validation", thresholds[model])):
            rows.append({
                "model": model, "policy": policy, "t": threshold, "n_test": len(y),
                "cost": policy_cost(prediction.test_probs, y, threshold),
                "handed_to_human": float((prediction.test_probs.max(1) < threshold).mean()),
            })  # fmt: skip
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    return thresholds


def _load_label_candidates() -> pd.DataFrame:
    """Test items that three or more models of our reference run confidently label differently from the gold label."""
    with (
        resources.files("text_classification_workshop.resources").joinpath("label_error_candidates.csv").open() as file
    ):
        return pd.read_csv(file)


def show_label_candidates(route: Task) -> None:
    candidates = _load_label_candidates()
    route_candidates = candidates[candidates.task == "route"]
    matches = sum(
        str(route["test_text"][i])[:60] == str(text)[:60]
        for i, text in zip(route_candidates.i, route_candidates.text, strict=True)
    )
    print(
        f"routing candidates: {len(route_candidates)} | spam candidates: {(candidates.task == 'spam').sum()} | "
        f"text matches your test set: {matches}/{len(route_candidates)}"
    )
    with pd.option_context("display.max_colwidth", 90, "display.width", 250):
        print(route_candidates[["i", "text", "gold", "majority_pred", "n_models"]].head(10).to_string(index=False))


def report_label_error_audit(verdict: Mapping[int, str] | EllipsisType | None, route: Task, board: Scoreboard) -> None:
    """`verdict` (TODO 8.1): test index -> "gold" | "model" | "ambiguous", for the first 10 routing candidates."""
    candidates = _load_label_candidates()
    route_candidates = candidates[candidates.task == "route"]
    n_route_candidates = len(route_candidates)
    verdict = value_or_placeholder(verdict, "8.1", dict.fromkeys(route_candidates.i[:10].tolist(), "ambiguous"))
    counts = pd.Series(verdict).value_counts().to_dict()
    n_bad = (counts.get("model", 0) + 0.5 * counts.get("ambiguous", 0)) / max(len(verdict), 1) * n_route_candidates
    print(
        "verdicts:",
        counts,
        f"-> about {n_bad:.0f} of the {n_route_candidates} candidates have a wrong or arguable gold label",
    )
    print(
        f"=> rough accuracy ceiling on the 500 routing test items: {1 - n_bad / len(route['test_y']):.3f} "
        "(an upper bound: unflagged label errors lower it further)"
    )
    print(f"best routing accuracy, live or reference: {board.get_best_accuracy('route'):.3f}")
    print("\nspam candidates (all gold = ham, models say spam):")
    spam_candidates = candidates[candidates.task == "spam"]
    for i, text in zip(spam_candidates.i, spam_candidates.text, strict=True):
        print(f"   i={i:<4d} {text.splitlines()[0][:90]}")


def show_recommendation(recommendation: Mapping[str, tuple[str, str]], guess: Mapping[str, str]) -> None:
    for scenario, (model, number) in recommendation.items():
        print(f"{scenario[:62]:<62} -> {model:<38} | {number}")
    print("\nyour guess in section 2:", guess)


def show_temperature_scaling(validation: Mapping[str, ValidationPredictions], route: Task) -> None:
    for model, prediction in validation.items():
        temperature = fit_temperature(prediction.val_probs, prediction.val_y)
        y = route["test_y"][: len(prediction.test_probs)]
        ece_before = expected_calibration_error(prediction.test_probs, y)
        ece_after = expected_calibration_error(apply_temperature(prediction.test_probs, temperature), y)
        accuracy = (prediction.test_probs.argmax(1) == y).mean()
        print(
            f"{model:<22} T={temperature:.1f} (fitted on validation) | test ECE {ece_before:.3f} -> {ece_after:.3f} | "
            f"accuracy unchanged: {accuracy:.3f}"
        )


def show_cascade(
    fast_model: str,
    fast_run: Mapping[str, Any],
    d3_run: Mapping[str, Any],
    route: Task,
    error_cost: float = 1.0,
    escalation_cost: float = 0.3,
) -> None:
    """The fast model answers when it is confident, D3 answers the rest. The threshold minimises
    error_cost x errors + escalation_cost x escalations on the validation items that both models have."""
    position_in_fast = {int(i): j for j, i in enumerate(fast_run["val_idx"])}
    shared = [(position_in_fast[int(i)], j) for j, i in enumerate(d3_run["val_idx"]) if int(i) in position_in_fast]
    if len(shared) < _MIN_SHARED_VALIDATION_ITEMS:
        print(f"too few shared validation items ({len(shared)})")
        return
    fast_positions, d3_positions = (np.array(p) for p in zip(*shared, strict=True))
    fast_val, d3_val = fast_run["val"][fast_positions], d3_run["val"][d3_positions]
    val_y = route["train_y"][np.asarray(d3_run["val_idx"])[d3_positions]]
    rows = []
    for threshold in THRESHOLD_GRID:
        accuracy, escalated = _run_cascade(fast_val, d3_val, val_y, threshold)
        objective = error_cost * (1 - accuracy) + escalation_cost * escalated
        rows.append({"t": threshold, "val_acc": accuracy, "escalated": escalated, "objective": objective})
    best = min(rows, key=lambda row: row["objective"])
    print(f"validation ({len(shared)} items), a few thresholds:")
    print(
        pd.DataFrame([r for r in rows if r["t"] in {0.0, 0.3, 0.5, 0.7, 0.9} or r is best])
        .round(3)
        .to_string(index=False)
    )

    d3_test = d3_run["route"]["probs"]
    y = route["test_y"][: len(d3_test)]
    fast_test = fast_run["probs"][: len(d3_test)]
    accuracy, escalated = _run_cascade(fast_test, d3_test, y, best["t"])
    fast_latency_ms = 22.0 if "Modern" in fast_model else 2.0
    print(
        f"chosen t={best['t']:.2f} (validation) -> TEST on {len(y)} items: "
        f"{fast_model} alone {(fast_test.argmax(1) == y).mean():.3f} | "
        f"D3 alone {(d3_test.argmax(1) == y).mean():.3f} | "
        f"cascade {accuracy:.3f} | {100 * escalated:.0f}% escalated to D3 | "
        f"mean latency ~{fast_latency_ms + escalated * d3_run['route']['p50_ms']:.0f} ms"
    )


def _run_cascade(fast_probs: np.ndarray, d3_probs: np.ndarray, y: np.ndarray, threshold: float) -> tuple[float, float]:
    escalated = fast_probs.max(1) < threshold
    predictions = np.where(escalated, d3_probs.argmax(1), fast_probs.argmax(1))
    return float((predictions == y).mean()), float(escalated.mean())
