"""Figures. One colour per model family (Okabe-Ito, colour-blind safe). Plotting never changes a number."""

import itertools
import textwrap
from collections.abc import Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from text_classification_workshop.data import Task
from text_classification_workshop.reference_run import CURVE_K, THRESHOLD_GRID
from text_classification_workshop.scoreboard import (
    D3_ZERO_SHOT,
    REFERENCE_RESULTS,
    Scoreboard,
    get_reference_metric,
)

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
})  # fmt: skip
FAMILY_COLORS = {
    "TF-IDF": "#555555",
    "ModernBERT": "#0072B2",
    "D3": "#D55E00",
    "Qwen": "#009E73",
    "Laya": "#CC79A7",
    "Naive Bayes": "#7B3294",
}
SPLIT_COLORS = {"train_full": "#BBBBBB", "train_few": "#E69F00", "test": "#56B4E9"}
_MIN_ITEMS_PER_RELIABILITY_BIN = 5  # fewer items per bin are noise
_LABEL_HEIGHT = 0.02  # in accuracy units: labels closer than this overlap


def get_family_color(model: str) -> str:
    return next((color for family, color in FAMILY_COLORS.items() if family in model), "#000000")


def _show(figure: Figure) -> None:
    figure.tight_layout()
    plt.show()
    plt.close(figure)


def show_routing_schematic() -> None:
    figure, ax = plt.subplots(figsize=(11, 3.9))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4)
    ax.axis("off")

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        color: str,
        *,
        ls: str = "-",
        fs: int = 11,
        bold: bool = False,
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", fc=color, ec="#333333", lw=1.5, ls=ls
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")

    def arrow(x0: float, y0: float, x1: float, y1: float, ls: str = "-", color: str = "#333333") -> None:
        ax.add_patch(
            FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, lw=1.5, color=color, ls=ls)
        )

    box(0.1, 1.6, 2.0, 1.0, "customer message\n(text or JSON)", "#F2F2F2")
    box(3.0, 1.35, 2.7, 1.5, "ROUTER\n(what we build:\nclassifier or\ndecision model)", "#DCEBF7", bold=True)
    arrow(2.15, 2.1, 2.95, 2.1)
    agents = ((3.25, "agent 1: top up failed"), (2.6, "agent 2: pending transfer"), (1.95, "...  (20 agents)"))
    for i, (y, text) in enumerate(agents):
        box(6.7, y, 2.9, 0.5, text, "#FFFFFF", fs=10)
        arrow(5.75, 2.1 + 0.15 * (1 - i), 6.65, y + 0.25)
    box(6.7, 1.15, 2.9, 0.55, "none: out of scope", "#FBE3D6", fs=10, bold=True)
    arrow(5.75, 1.9, 6.65, 1.42)
    box(6.7, 0.1, 2.9, 0.6, "human handoff", "#FFF5CC", ls="--", fs=10, bold=True)
    ax.plot([4.35, 4.35], [1.3, 0.4], color="#8A6D00", lw=1.5, ls="--")
    arrow(4.35, 0.4, 6.65, 0.4, ls="--", color="#8A6D00")
    ax.text(4.5, 0.55, "confidence < t (section 7)", fontsize=10, color="#8A6D00", ha="left", style="italic")
    ax.text(9.75, 2.85, "21 options:\none of 20 agents\nor `none`", fontsize=10, va="center")
    ax.set_title("What routing should look like: every message gets an agent, `none`, or a human", loc="left")
    _show(figure)


def show_dataset_overview(spam: Task, route: Task) -> None:
    figure = plt.figure(figsize=(13, 9.5))
    grid = figure.add_gridspec(2, 2, width_ratios=[1, 1.6], height_ratios=[1, 1.15])
    _plot_spam_balance(figure.add_subplot(grid[0, 0]), spam)
    _plot_confusable_pairs(figure.add_subplot(grid[1, 0]), route)
    _plot_route_splits(figure.add_subplot(grid[:, 1]), route)
    _show(figure)


def _plot_spam_balance(ax: Axes, spam: Task) -> None:
    x = np.arange(2)
    width = 0.36
    for j, (split, y) in enumerate((("train", spam["train_y"]), ("test", spam["test_y"]))):
        counts = [int((y == 0).sum()), int((y == 1).sum())]
        color = SPLIT_COLORS["train_full" if split == "train" else "test"]
        bars = ax.bar(x + (j - 0.5) * width, counts, width, color=color, label=split)
        for bar, count in zip(bars, counts, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, count, str(count), ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(["ham", "spam"])
    ax.set_ylabel("emails")
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(0, max(len(spam["train_y"]) / 2, 1) * 1.25)
    ax.set_title(f"Spam: 50% spam in train, {round(100 * spam['test_y'].mean())}% in test", loc="left")


def _plot_confusable_pairs(ax: Axes, route: Task) -> None:
    """Cross-validated TF-IDF confusions on Banking77 train."""
    pairs = route.get("confusable_pairs", [])[:6][::-1]
    ax.barh(range(len(pairs)), [count for count, _, _ in pairs], color="#BBBBBB")
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([f"{a.replace('_', ' ')}\n<-> {b.replace('_', ' ')}" for _, a, b in pairs], fontsize=10)
    ax.set_xlabel("confusions (cross-validated TF-IDF)")
    ax.set_title("Most confusable agent pairs", loc="left")


def _plot_route_splits(ax: Axes, route: Task) -> None:
    none_idx = route["none_idx"]
    if none_idx is None:
        raise ValueError("the routing task needs a `none` option")
    n_options = len(route["labels"])
    y_positions = np.arange(n_options)[::-1]
    height = 0.27
    splits = (
        ("train_full", route["train_y"]),
        ("train_few", route.get("few_y", np.array([], int))),
        ("test", route["test_y"]),
    )
    for j, (split, y) in enumerate(splits):
        counts = np.bincount(y, minlength=n_options)
        offset = (1 - j) * height
        bars = ax.barh(y_positions + offset, counts, height, color=SPLIT_COLORS[split], label=f"{split} ({len(y)})")
        bars[none_idx].set_hatch("///")
        bars[none_idx].set_edgecolor("#333333")
        none_count = int(counts[none_idx])
        ax.text(none_count + 3, float(y_positions[none_idx] + offset), str(none_count), va="center", fontsize=9)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([textwrap.fill(label.replace("_", " "), 34) for label in route["labels"]], fontsize=10)
    ax.get_yticklabels()[none_idx].set_fontweight("bold")
    ax.get_yticklabels()[none_idx].set_color("#D55E00")
    ax.set_xlabel("messages per option (`none` hatched)")
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
    ax.set_title("Routing: 21 options, messages per split", loc="left")


def show_label_curve(
    curve_tfidf: Mapping[int, float],
    curve_modernbert: Mapping[int, float],
    prediction: Mapping[int, float],
    zero_shot: Mapping[str, float],
    curve_naive_bayes: Mapping[int, float] | None = None,
) -> None:
    """Routing test accuracy vs labelled examples per agent. `zero_shot` models are horizontal lines."""
    reference_modernbert = {
        8: get_reference_metric("route", "ModernBERT (176 labels, train_few)"),
        150: get_reference_metric("route", "ModernBERT (3010 labels)"),
    }
    figure, ax = plt.subplots(figsize=(8.5, 4.6))
    label_x = CURVE_K[-1] * 1.12
    ax.plot(list(curve_tfidf), list(curve_tfidf.values()), "s-", color=FAMILY_COLORS["TF-IDF"])
    ax.text(label_x, list(curve_tfidf.values())[-1], "TF-IDF (you)", color=FAMILY_COLORS["TF-IDF"], va="center")
    ax.plot(
        list(reference_modernbert),
        list(reference_modernbert.values()),
        "o--",
        color=FAMILY_COLORS["ModernBERT"],
        mfc="white",
        alpha=0.8,
    )
    if curve_modernbert:
        ax.plot(list(curve_modernbert), list(curve_modernbert.values()), "o-", color=FAMILY_COLORS["ModernBERT"], ms=8)
    if curve_naive_bayes:
        ax.plot(
            list(curve_naive_bayes), list(curve_naive_bayes.values()), "D-", color=FAMILY_COLORS["Naive Bayes"], ms=6
        )
        ax.text(
            label_x,
            list(curve_naive_bayes.values())[-1],
            "naive Bayes",
            color=FAMILY_COLORS["Naive Bayes"],
            va="center",
        )
    last_modernbert = list(curve_modernbert.values())[-1] if curve_modernbert else reference_modernbert[150]
    who = "you; hollow = reference" if curve_modernbert else "reference run"
    ax.text(label_x, last_modernbert + 0.02, f"ModernBERT ({who})", color=FAMILY_COLORS["ModernBERT"], va="center")
    for model, accuracy in zero_shot.items():
        if not np.isnan(accuracy):
            ax.axhline(accuracy, color=get_family_color(model), ls=":", lw=1.8)
            label = f"{model.split(' (')[0]}, 0 labels: {accuracy:.2f}"
            ax.text(CURVE_K[0] * 0.92, accuracy + 0.012, label, color=get_family_color(model), fontsize=10, ha="left")
    if prediction:
        ax.plot(list(prediction), list(prediction.values()), "x", color="black", ms=9, label="your prediction")
        ax.legend(frameon=False, loc="center right")
    ax.set_xscale("log")
    ax.set_xticks(CURVE_K)
    ax.set_xticklabels([str(k) for k in CURVE_K])
    ax.set_xlim(CURVE_K[0] * 0.85, CURVE_K[-1] * 3.2)
    ax.set_xlabel("labelled examples per agent (k, log scale)")
    ax.set_ylabel("test accuracy (500 messages)")
    ax.set_title(
        _get_label_curve_title(curve_modernbert or reference_modernbert, zero_shot.get(D3_ZERO_SHOT, float("nan"))),
        loc="left",
    )
    ax.grid(alpha=0.25)
    _show(figure)


def _get_label_curve_title(modernbert_curve: Mapping[int, float], d3_accuracy: float) -> str:
    below = [k for k, accuracy in modernbert_curve.items() if accuracy < d3_accuracy]
    above = [k for k, accuracy in modernbert_curve.items() if accuracy >= d3_accuracy]
    if below and above and max(below) < min(above):
        return f"ModernBERT passes zero-shot D3 between k = {max(below)} and k = {min(above)} labels per agent"
    return "Routing test accuracy vs labelled examples per agent"


def plot_reliability(
    items: Sequence[tuple[str, np.ndarray, np.ndarray]], ece: Callable[[np.ndarray, np.ndarray, int], float]
) -> None:
    """One reliability line per (model, probs, y). Dashed = fewer labels (k=32)."""
    figure, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls=":")
    ax.text(0.62, 0.56, "perfect calibration", color="#777777", rotation=40, fontsize=10)
    for model, probs, y in items:
        confidence = probs.max(1)
        correct = (probs.argmax(1) == y).astype(float)
        bin_confidence, bin_accuracy = [], []
        for low, high in itertools.pairwise(np.linspace(0, 1, 11)):
            in_bin = (confidence > low) & (confidence <= high)
            if in_bin.sum() >= _MIN_ITEMS_PER_RELIABILITY_BIN:
                bin_confidence.append(confidence[in_bin].mean())
                bin_accuracy.append(correct[in_bin].mean())
        style = "o--" if "k=32" in model else "o-"
        ax.plot(
            bin_confidence,
            bin_accuracy,
            style,
            color=get_family_color(model),
            label=f"{model}  (ECE {ece(probs, y, 15):.3f})",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("confidence (bin mean)")
    ax.set_ylabel("accuracy in the bin")
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=10)
    ax.set_title("Routing test: is the confidence honest?", loc="left")
    _show(figure)


def plot_threshold_costs(
    validation: Mapping[str, tuple[np.ndarray, np.ndarray]],
    policy_cost: Callable[[np.ndarray, np.ndarray, float], float],
    thresholds: Mapping[str, float],
) -> None:
    """Validation cost per threshold, for each model's (validation probs, validation labels)."""
    figure, ax = plt.subplots(figsize=(7.5, 4))
    for model, (probs, y) in validation.items():
        costs = [policy_cost(probs, y, t) for t in THRESHOLD_GRID]
        style = "-" if "D3" in model or "Qwen" in model else "--"
        ax.plot(
            THRESHOLD_GRID, costs, style, color=get_family_color(model), label=f"{model} (t = {thresholds[model]:.2f})"
        )
        ax.plot(
            [thresholds[model]], [policy_cost(probs, y, thresholds[model])], "o", color=get_family_color(model), ms=8
        )
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlim(0, 1)
    ax.set_xlabel("threshold t: below it, a human takes the message")
    ax.set_ylabel("mean cost per message (validation)")
    ax.set_title("Cost on VALIDATION vs threshold (dot = the t you chose)", loc="left")
    ax.grid(alpha=0.25)
    _show(figure)


def show_tradeoff(board: Scoreboard, task_name: str = "route") -> None:
    """Accuracy vs latency. Filled markers = live runs, hollow = reference runs."""
    points = _collect_latency_points(board, task_name)
    if not points:
        print("(no results with a latency yet)")
        return
    figure, ax = plt.subplots(figsize=(10, 5.6))
    placed = [(np.log10(latency) - 0.05, np.log10(latency) + 0.05, accuracy) for _, latency, accuracy, _ in points]
    for name, latency, accuracy, live in sorted(points, key=lambda p: (-p[2], p[1])):
        color = get_family_color(name)
        ax.scatter(latency, accuracy, s=70, color=color if live else "white", edgecolor=color, linewidth=1.8, zorder=3)
        label = name.replace(" (zero-shot)", "")
        x0 = np.log10(latency * 1.15)
        x1 = x0 + 0.03 * len(label)
        dy = 0.0
        while any(x0 < b1 and b0 < x1 and abs(accuracy + dy - by) < _LABEL_HEIGHT for b0, b1, by in placed):
            dy -= 0.022  # move the label down while it overlaps a marker or another label
        placed.append((x0, x1, accuracy + dy))
        if dy:
            ax.plot([latency, latency * 1.13], [accuracy, accuracy + dy], color=color, lw=0.8, alpha=0.7)
        ax.text(latency * 1.15, accuracy + dy, label, fontsize=10, va="center", color=color)
    ax.set_xscale("log")
    ax.set_xlim(min(p[1] for p in points) / 1.6, max(p[1] for p in points) * 6)
    batched = any(name.endswith(" *") for name, *_ in points)
    ax.set_xlabel("latency per message, p50, ms (log scale)" + ("; * = ms per item in batches of 4" if batched else ""))
    ax.set_ylabel("test accuracy")
    ax.grid(alpha=0.25)
    ax.set_title("Routing: accuracy vs latency (filled = your live run, hollow = reference run)", loc="left")
    _show(figure)


def _collect_latency_points(board: Scoreboard, task_name: str) -> list[tuple[str, float, float, bool]]:
    points = []
    for (task, model), row in board.rows.items():
        p50_ms, ms_per_item, accuracy = row.get("p50_ms"), row.get("ms_per_item"), row.get("acc")
        latency = p50_ms or ms_per_item
        if task == task_name and isinstance(latency, float) and isinstance(accuracy, float):
            points.append((model if p50_ms else f"{model} *", latency, accuracy, True))
    live_models = {model for task, model in board.rows if task == task_name}
    reference = REFERENCE_RESULTS[(REFERENCE_RESULTS.task == task_name) & REFERENCE_RESULTS.p50_ms.notna()]
    for model, latency, accuracy in zip(reference.model, reference.p50_ms, reference.acc, strict=True):
        if model not in live_models:
            points.append((model, float(latency), float(accuracy), False))
    return points
