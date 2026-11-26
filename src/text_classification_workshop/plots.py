"""Figures: one colour per model family in every plot (Okabe-Ito, colour-blind safe).

Plotting never changes a number.
"""

import itertools
import textwrap
from collections.abc import Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from text_classification_workshop.config import CURVE_K, GRID
from text_classification_workshop.results import STATIC, get_static_float, static
from text_classification_workshop.session import SESSION, FloatArray, IntArray
from text_classification_workshop.tasks import load_route_meta

type CostFn = Callable[[FloatArray, IntArray, float], float]
type EceFn = Callable[[FloatArray, IntArray, int], float]

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
})  # fmt: skip
FAMILY_COLORS = {
    "TF-IDF": "#555555",
    "ModernBERT": "#0072B2",
    "Kai": "#D55E00",
    "Qwen3.5": "#009E73",
    "Laya": "#CC79A7",
}
SPLIT_COLORS = {"train_full": "#BBBBBB", "train_few": "#E69F00", "test": "#56B4E9"}  # data splits (not models)
_FAMILY_KEYS = (
    ("TF-IDF", "TF-IDF"),
    ("ModernBERT", "ModernBERT"),
    ("Kai", "Kai"),
    ("Qwen", "Qwen3.5"),
    ("Laya", "Laya"),
)


def get_family(model: str) -> str | None:
    return next((family for key, family in _FAMILY_KEYS if key in model), None)


def get_family_color(model: str) -> str:
    return FAMILY_COLORS.get(get_family(model) or "", "#000000")


def _humanize_label(name: str, width: int = 30) -> str:
    return "\n".join(textwrap.wrap(name.replace("_", " "), width))


def _show(fig: Figure) -> None:
    fig.tight_layout()
    plt.show()
    plt.close(fig)


# ------------------------------------------------------------------ section 2: what routing should look like


def show_routing_schematic() -> None:
    fig, ax = plt.subplots(figsize=(11, 3.9))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4)
    ax.axis("off")

    def box(
        x: float, y: float, w: float, h: float, text: str, fc: str, *, ls: str = "-", fs: int = 11, bold: bool = False
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", fc=fc, ec="#333333", lw=1.5, ls=ls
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
    for i, (y, t) in enumerate(agents):
        box(6.7, y, 2.9, 0.5, t, "#FFFFFF", fs=10)
        arrow(5.75, 2.1 + 0.15 * (1 - i), 6.65, y + 0.25)
    box(6.7, 1.15, 2.9, 0.55, "none: out of scope", "#FBE3D6", fs=10, bold=True)
    arrow(5.75, 1.9, 6.65, 1.42)
    box(6.7, 0.1, 2.9, 0.6, "human handoff", "#FFF5CC", ls="--", fs=10, bold=True)
    ax.plot([4.35, 4.35], [1.3, 0.4], color="#8A6D00", lw=1.5, ls="--")
    arrow(4.35, 0.4, 6.65, 0.4, ls="--", color="#8A6D00")
    ax.text(4.5, 0.55, "confidence < t (section 7)", fontsize=10, color="#8A6D00", ha="left", style="italic")
    ax.text(9.75, 2.85, "21 options:\none of 20 agents\nor `none`", fontsize=10, va="center")
    ax.set_title("What routing should look like: every message gets an agent, `none`, or a human", loc="left")
    _show(fig)


# ------------------------------------------------------------------ section 2: dataset overview


def _plot_spam_balance(ax: Axes) -> None:
    ds = SESSION.get_task("spam")
    x = np.arange(2)
    w = 0.36
    for j, (split, y) in enumerate((("train", ds["train_y"]), ("test", ds["test_y"]))):
        counts = [int((y == 0).sum()), int((y == 1).sum())]
        bars = ax.bar(
            x + (j - 0.5) * w, counts, w, color=SPLIT_COLORS["train_full" if split == "train" else "test"], label=split
        )
        for b, c in zip(bars, counts, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, c, str(c), ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(["ham", "spam"])
    ax.set_ylabel("emails")
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(0, max(len(ds["train_y"]) / 2, 1) * 1.25)
    ax.set_title(f"Spam: 50% spam in train, {round(100 * ds['test_y'].mean())}% in test", loc="left")


def _plot_route_splits(ax: Axes) -> None:
    dr = SESSION.get_task("route")
    none_idx = dr["none_idx"]
    if none_idx is None:
        raise ValueError("the routing task needs a `none` option")
    labels = dr["labels"]
    k = len(labels)
    yk = np.arange(k)[::-1]
    h = 0.27
    splits = (("train_full", dr["train_y"]), ("train_few", dr.get("few_y", np.array([], int))), ("test", dr["test_y"]))
    for j, (split, y) in enumerate(splits):
        counts = np.bincount(np.asarray(y), minlength=k)
        bars = ax.barh(yk + (1 - j) * h, counts, h, color=SPLIT_COLORS[split], label=f"{split} ({len(y)})")
        bars[none_idx].set_hatch("///")
        bars[none_idx].set_edgecolor("#333333")
        ax.text(counts[none_idx] + 3, yk[none_idx] + (1 - j) * h, str(counts[none_idx]), va="center", fontsize=9)
    ax.set_yticks(yk)
    ax.set_yticklabels([_humanize_label(label, 34) for label in labels], fontsize=10)
    ax.get_yticklabels()[none_idx].set_fontweight("bold")
    ax.get_yticklabels()[none_idx].set_color("#D55E00")
    ax.set_xlabel("messages per option (`none` hatched)")
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
    ax.set_title("Routing: 21 options, messages per split", loc="left")


def show_dataset_overview() -> None:
    fig = plt.figure(figsize=(13, 9.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.6], height_ratios=[1, 1.15])
    # spam: ham/spam in train vs test (the builder does not store which test items are "hard")
    _plot_spam_balance(fig.add_subplot(gs[0, 0]))
    # the most confusable agent pairs (cross-validated TF-IDF errors on Banking77 train)
    ax = fig.add_subplot(gs[1, 0])
    pairs = load_route_meta()["top_confusable_pairs"][:6][::-1]
    ax.barh(range(len(pairs)), [p[0] for p in pairs], color="#BBBBBB")
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([f"{a.replace('_', ' ')}\n<-> {b.replace('_', ' ')}" for _, a, b in pairs], fontsize=10)
    ax.set_xlabel("confusions (cross-validated TF-IDF)")
    ax.set_title("Most confusable agent pairs", loc="left")
    # routing: 21 options x 3 splits
    _plot_route_splits(fig.add_subplot(gs[:, 1]))
    _show(fig)


# ------------------------------------------------------------------ section 4: label curve


def show_label_curve(
    curve_tfidf: Mapping[int, float],
    curve_mbert: Mapping[int, float] | None,
    prediction: Mapping[int, float] | None,
    zero_shot: Mapping[str, float | None] | None = None,
) -> None:
    """Routing test accuracy vs labelled examples per agent. `zero_shot`: {model: accuracy} as horizontal lines."""
    ref = {
        8: get_static_float("route", "ModernBERT (176 labels, train_few)"),
        150: get_static_float("route", "ModernBERT (3010 labels)"),
    }
    zs = zero_shot or {"Kai 0.6B (zero-shot)": static("route", "Kai 0.6B (zero-shot)")}
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    xe = CURVE_K[-1] * 1.12
    ax.plot(list(curve_tfidf), list(curve_tfidf.values()), "s-", color=FAMILY_COLORS["TF-IDF"])
    ax.text(xe, list(curve_tfidf.values())[-1], "TF-IDF (you)", color=FAMILY_COLORS["TF-IDF"], va="center")
    ax.plot(list(ref), list(ref.values()), "o--", color=FAMILY_COLORS["ModernBERT"], mfc="white", alpha=0.8)
    mb = dict(curve_mbert or {})
    if mb:
        ax.plot(list(mb), list(mb.values()), "o-", color=FAMILY_COLORS["ModernBERT"], ms=8)
    ax.text(
        xe, (list(mb.values()) or [ref[150]])[-1] + 0.02,
        "ModernBERT (%s)" % ("you; hollow = reference" if mb else "reference run"),
        color=FAMILY_COLORS["ModernBERT"], va="center",
    )  # fmt: skip
    for m, a in zs.items():
        if a is not None:
            ax.axhline(a, color=get_family_color(m), ls=":", lw=1.8)
            ax.text(
                CURVE_K[0] * 0.92,
                a + 0.012,
                f"{m.split(' (')[0]}, 0 labels: {a:.2f}",
                color=get_family_color(m),
                fontsize=10,
                ha="left",
            )
    if prediction:
        ax.plot(list(prediction), list(prediction.values()), "x", color="black", ms=9, label="your prediction")
        ax.legend(frameon=False, loc="center right")
    kai = next((a for m, a in zs.items() if "Kai" in m and a is not None), None)
    pts = mb or ref
    above = [k for k in sorted(pts) if pts[k] >= kai] if kai is not None else []
    below = [k for k in sorted(pts) if kai is not None and pts[k] < kai]
    if above and below and max(below) < min(above):
        title = f"ModernBERT passes zero-shot Kai between k = {max(below)} and k = {min(above)} labels per agent"
    else:
        title = "Routing test accuracy vs labelled examples per agent"
    ax.set_xscale("log")
    ax.set_xticks(CURVE_K)
    ax.set_xticklabels([str(k) for k in CURVE_K])
    ax.set_xlim(CURVE_K[0] * 0.85, CURVE_K[-1] * 3.2)
    ax.set_xlabel("labelled examples per agent (k, log scale)")
    ax.set_ylabel("test accuracy (500 messages)")
    ax.set_title(title, loc="left")
    ax.grid(alpha=0.25)
    _show(fig)


# ------------------------------------------------------------------ section 7


def plot_reliability(items: Sequence[tuple[str, FloatArray, IntArray]], ece_fn: EceFn) -> None:
    """One reliability line per model (model name, probs, y). Colour = family, dashed = fewer labels."""
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls=":")
    ax.text(0.62, 0.56, "perfect calibration", color="#777777", rotation=40, fontsize=10)
    edges = np.linspace(0, 1, 11)
    for m, p, y in items:
        conf = p.max(1)
        acc = (p.argmax(1) == y).astype(float)
        xs, ys = [], []
        for lo, hi in itertools.pairwise(edges):
            mk = (conf > lo) & (conf <= hi)
            if mk.sum() >= 5:  # noqa: PLR2004 - fewer items per bin are noise
                xs.append(conf[mk].mean())
                ys.append(acc[mk].mean())
        style = "o-" if "k=32" not in m else "o--"
        ax.plot(xs, ys, style, color=get_family_color(m), label=f"{m}  (ECE {ece_fn(p, y, 15):.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("confidence (bin mean)")
    ax.set_ylabel("accuracy in the bin")
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=10)
    ax.set_title("Routing test: is the confidence honest?", loc="left")
    _show(fig)


def plot_threshold_costs(sel: Mapping[str, dict], cost: CostFn, thresholds: Mapping[str, float]) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for m, d in sel.items():
        ys = [cost(*d["val"], t) for t in GRID]
        style = "-" if "Kai" in m or "Qwen" in m else "--"
        ax.plot(GRID, ys, style, color=get_family_color(m), label=f"{m} (t = {thresholds[m]:.2f})")
        ax.plot([thresholds[m]], [cost(*d["val"], thresholds[m])], "o", color=get_family_color(m), ms=8)
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlim(0, 1)
    ax.set_xlabel("threshold t: below it, a human takes the message")
    ax.set_ylabel("mean cost per message (validation)")
    ax.set_title("Cost on VALIDATION vs threshold (dot = the t you chose)", loc="left")
    ax.grid(alpha=0.25)
    _show(fig)


# ------------------------------------------------------------------ section 9: accuracy vs latency


def _collect_tradeoff_points(task: str) -> list[tuple[str, float, float, bool]]:
    pts = []
    for (t, m), r in SESSION.scores.items():
        lat, acc = r.get("p50_ms") or r.get("ms_per_item"), r.get("acc")
        if t == task and isinstance(lat, int | float) and lat and isinstance(acc, int | float):
            pts.append((m + ("" if r.get("p50_ms") else " *"), float(lat), float(acc), True))
    live_names = {m for (t, m) in SESSION.scores if t == task}
    for (t, m), r in STATIC.items():
        lat, acc = r.get("p50_ms"), r.get("acc")
        if t == task and isinstance(lat, int | float) and isinstance(acc, int | float) and m not in live_names:
            pts.append((m, float(lat), float(acc), False))
    return pts


def show_tradeoff(task: str = "route") -> None:
    pts = _collect_tradeoff_points(task)
    if not pts:
        print("(no results with a latency yet)")
        return
    fig, ax = plt.subplots(figsize=(10, 5.6))
    placed = [(np.log10(lat) - 0.05, np.log10(lat) + 0.05, acc) for _, lat, acc, _ in pts]  # markers are obstacles too
    for name, lat, acc, live in sorted(pts, key=lambda p: (-p[2], p[1])):
        c = get_family_color(name)
        ax.scatter(lat, acc, s=70, color=c if live else "white", edgecolor=c, linewidth=1.8, zorder=3)
        label = name.replace(" (zero-shot)", "")
        x0 = np.log10(lat * 1.15)
        x1 = x0 + 0.03 * len(label)
        dy = 0.0
        while any(x0 < b1 and b0 < x1 and abs(acc + dy - by) < 0.02 for b0, b1, by in placed):  # noqa: PLR2004
            dy -= 0.022  # nudge a label down while it would overlap a marker or a label
        placed.append((x0, x1, acc + dy))
        if dy:
            ax.plot([lat, lat * 1.13], [acc, acc + dy], color=c, lw=0.8, alpha=0.7)
        ax.text(lat * 1.15, acc + dy, label, fontsize=10, va="center", color=c)
    ax.set_xscale("log")
    ax.set_xlim(min(p[1] for p in pts) / 1.6, max(p[1] for p in pts) * 6)
    batched = any(n.endswith(" *") for n, *_ in pts)
    ax.set_xlabel("latency per message, p50, ms (log scale)" + ("; * = ms per item in batches of 4" if batched else ""))
    ax.set_ylabel("test accuracy")
    ax.grid(alpha=0.25)
    ax.set_title("Routing: accuracy vs latency (filled = your live run, hollow = reference run)", loc="left")
    _show(fig)
