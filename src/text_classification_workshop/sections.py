"""The plumbing of each notebook section: tables, runs and summaries around the participants' TODOs.

Nothing to learn here: the teaching code (models, prompts, TODOs) stays in the notebook.
"""

import inspect
import io
import time
from collections.abc import Callable, Mapping, Sequence
from importlib import resources
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from text_classification_workshop.config import CURVE_K, GRID, VAL_K
from text_classification_workshop.guards import check, need, todo
from text_classification_workshop.metrics import apply_temp, ece_score, fit_temp
from text_classification_workshop.plots import plot_reliability, plot_threshold_costs
from text_classification_workshop.results import STATIC, add_score, display_table, get_static_float, scoreboard
from text_classification_workshop.session import SESSION, FloatArray, Task
from text_classification_workshop.solutions import (
    ref_best_threshold,
    ref_choose_C,
    ref_ece,
    ref_flip_stats,
    ref_macro_f1,
    ref_policy_cost,
)
from text_classification_workshop.tasks import load_route_meta, ref_subset_k, val_items
from text_classification_workshop.tfidf import tfidf_fit_predict

type FlipFn = Callable[[ArrayLike, ArrayLike], dict[str, float]]
type Selection = dict[str, dict[str, Any]]  # model -> {"val": (probs, y), "test": probs, "idx": indices}

KAI = "Kai 0.6B (zero-shot)"
LAYA = "Laya 421M (zero-shot)"


def _route() -> Task:
    return SESSION.get_task("route")


def _spam() -> Task:
    return SESSION.get_task("spam")


def show_code(*functions: Callable[..., Any]) -> None:
    """Show the source code of package functions in the notebook, so that participants can read them."""
    source = "\n\n".join(map(inspect.getsource, functions))
    try:
        from IPython.display import Code, display  # noqa: PLC0415 - IPython exists only inside a notebook
    except ImportError:
        print(source)
        return
    display(Code(source, language="python"))


# ------------------------------------------------------------------ section 2


def show_training_examples() -> None:
    ds, dr = _spam(), _route()
    for y in (0, 1):
        i = int(np.where(ds["train_y"] == y)[0][0])
        print(f"=== spam task, label {ds['labels'][y]}, as the model sees it (JSON) ===")
        print(ds["train_states"][i][:400], "\n")
    print("=== routing: the options a zero-shot model gets (name + description), first 4 of 21 ===")
    for o in dr["options"][:4]:
        print("-", o["name"], ":", o["description"][:150])
    print("- ...\n-", dr["options"][-1]["name"], ":", dr["options"][-1]["description"])
    print("\nmost confusable agent pairs (cross-validation errors of a TF-IDF model on Banking77 train):")
    for _, a, b in load_route_meta()["top_confusable_pairs"][:5]:
        print(f"   {a:<38} <-> {b}")
    none_examples = [dr["train_text"][i] for i in np.where(dr["train_y"] == dr["none_idx"])[0][:3]]
    print("\n`none` training examples:", none_examples)


# ------------------------------------------------------------------ section 3


def show_always_ham(fn: Callable[[ArrayLike, ArrayLike, int], float]) -> None:
    y = _spam()["test_y"]
    pred = np.zeros(len(y), int)
    macro_f1 = todo("3.1", fn, ref_macro_f1)(y, pred, 2)
    print(f"always 'ham' on the spam test set: accuracy {float((pred == y).mean()):.3f} | macro-F1 {macro_f1:.3f}")


def show_tfidf_reference(tf: Mapping[str, dict]) -> None:
    from text_classification_workshop.results import check_tfidf  # noqa: PLC0415 - keeps the import list short

    add_score("spam", "TF-IDF + LR", tf["spam.full"]["probs"], 1000, p50_ms=tf["spam.full"]["p50_ms"])
    add_score("route", "TF-IDF + LR (3010 labels)", tf["route.full"]["probs"], 3010, p50_ms=tf["route.full"]["p50_ms"])
    add_score("route", "TF-IDF + LR (176 labels)", tf["route.few"]["probs"], 176, p50_ms=tf["route.few"]["p50_ms"])
    # second data check: same code + same seed must give the reference TF-IDF accuracies (0.875 / 0.836 / 0.546)
    check_tfidf(
        {k: float((v["probs"].argmax(1) == SESSION.get_task(k.split(".")[0])["test_y"]).mean()) for k, v in tf.items()}
    )
    scoreboard(cols=["task", "model", "n_train", "acc", "macro_f1", "p50_ms", "source"])


def show_cv(fn: Callable[..., tuple[float, dict[float, float]]], grid: Sequence[float]) -> float:
    """Choose C by cross-validation on TRAIN (the participant's function), then report the test macro-F1 once.

    Returns:
        The chosen C.
    """
    ds = _spam()
    t0 = time.time()
    best, scores = todo("3.2", fn, ref_choose_C)(ds["train_text"], ds["train_y"], grid)
    print(f"cross-validated macro-F1 on TRAIN ({time.time() - t0:.0f} s):", {c: round(v, 4) for c, v in scores.items()})
    check(
        best in grid and set(scores) == set(grid),
        f"best C = {best}, one score per C",
        "return (best_C, {C: score}) for every C in the grid",
    )
    p = tfidf_fit_predict(ds["train_text"], ds["train_y"], ds["test_text"], 2, C=best)["probs"]
    reference = SESSION.scores.get(("spam", "TF-IDF + LR"), {}).get("macro_f1")
    print(
        f"chosen C = {best} -> test macro-F1 {ref_macro_f1(ds['test_y'], p.argmax(1), 2):.3f} "
        f"(reported once; C=10 reference: {reference if reference is None else f'{reference:.3f}'})"
    )
    return best


# ------------------------------------------------------------------ section 4


def run_tfidf_curve(subset_fn: Callable[[Task, int], ArrayLike]) -> tuple[dict[int, float], dict[int, dict]]:
    """TF-IDF at every k of the label curve (+ validation predictions for section 7).

    Returns:
        ({k: test accuracy}, {k: fit result with validation probabilities, for k = 8 and k = VAL_K}).
    """
    dr = _route()
    sub = todo("4.1", subset_fn, ref_subset_k)
    curve: dict[int, float] = {}
    val: dict[int, dict] = {}
    for k in CURVE_K:
        s = np.asarray(sub(dr, k))
        vi = val_items(SESSION.limits.val_n, s) if k in {8, VAL_K} else None
        r = tfidf_fit_predict(
            [dr["train_text"][i] for i in s], dr["train_y"][s], dr["test_text"], 21,
            extra_texts=[dr["train_text"][i] for i in vi] if vi is not None else None,
        )  # fmt: skip
        curve[k] = float((r["probs"].argmax(1) == dr["test_y"]).mean())
        if vi is not None:
            val[k] = dict(r, val_idx=vi)
        if k == VAL_K:
            add_score("route", f"TF-IDF + LR k={k}", r["probs"], len(s), p50_ms=r["p50_ms"])
        print(f"TF-IDF k={k:3d}: test acc {curve[k]:.3f} (fit {r['train_s']:.1f} s)")
    return curve, val


# ------------------------------------------------------------------ section 5


def show_kai_input() -> None:
    dr = _route()
    print("QUESTION:", dr["question"])
    for o in [dr["options"][i] for i in dr["perm"]][:3]:
        print("OPTION  ", o["name"], "->", o["description"][:120])
    print("... (21 options in a fixed shuffled order) | STATE = the customer message, e.g.:", repr(dr["train_text"][0]))


def show_kai(kai_run: Mapping[str, Any]) -> None:
    for task in ("spam", "route"):
        if task in kai_run:
            add_score(task, KAI, kai_run[task]["probs"], 0, p50_ms=kai_run[task]["p50_ms"])
    scoreboard(
        cols=["task", "model", "n_train", "n", "acc", "macro_f1", "p50_ms", "source"],
        with_static=True,
        models=["Kai", "Laya"],
    )


def toy_probe(name: str, run: Callable[[list[str]], tuple[FloatArray, FloatArray]]) -> dict:  # noqa: ARG001
    print(
        "-> no live Kai: the probe runs on the CPU toy decision model (word overlap + a position bias) "
        "on 50 routing items"
    )
    return {"route (toy model)": run(_route()["test_states"][:50])}


def show_flip(flip: Mapping[str, tuple[FloatArray, FloatArray]] | None, fn: FlipFn) -> None:
    flip_stats = todo("5.1", fn, ref_flip_stats)
    for task, (a, b) in (flip or {}).items():
        r = flip_stats(a, b)
        if (task, KAI) in SESSION.scores:
            SESSION.scores[task, KAI]["order_flip"] = r["flip_rate"]
        print(
            f"{task:<18} order flip {r['flip_rate']:.2f} on {len(a)} items | mean confidence: "
            f"flipped {r['conf_flipped']:.2f} vs stable {r['conf_stable']:.2f}"
        )
    print(
        "reference (static, first 100 items): "
        f"Kai routing {get_static_float('route', KAI, 'order_flip'):.2f}, "
        f"spam {get_static_float('spam', KAI, 'order_flip'):.2f} | "
        f"Laya routing {get_static_float('route', LAYA, 'order_flip'):.2f}, "
        f"spam {get_static_float('spam', LAYA, 'order_flip'):.2f}"
    )


def show_opaque(pair: tuple[FloatArray, FloatArray], who: str) -> None:
    y = _route()["test_y"][: len(pair[0])]
    print(
        f"{who} on the first {len(y)} routing items: real names acc {(pair[0].argmax(1) == y).mean():.2f} | "
        f"opaque names acc {(pair[1].argmax(1) == y).mean():.2f} (small sample: a hint, not a measurement)"
    )
    print(
        f"reference (static): Kai opaque-name accuracy {get_static_float('route', KAI, 'opaque_acc'):.2f} on the first "
        f"100 routing items (full-test accuracy {get_static_float('route', KAI):.2f})"
    )


# ------------------------------------------------------------------ section 6


def show_qwen(qwen: Mapping[str, dict], flip_fn: FlipFn) -> None:
    flip_stats = todo("5.1", flip_fn, ref_flip_stats)
    for task in ("spam", "route"):
        if task in qwen:
            q = qwen[task]
            flip = flip_stats(q["probs"][: len(q["rev"])], q["rev"])["flip_rate"] if "rev" in q else None
            add_score(
                task,
                "Qwen3.5 (zero-shot)",
                q["probs"],
                0,
                source=f"live ({qwen['name']})",
                ms_per_item=q["ms"],
                order_flip=flip,
            )
    scoreboard(
        cols=["task", "model", "n", "acc", "macro_f1", "ece", "ms_per_item", "p50_ms", "order_flip", "note", "source"],
        with_static=True, models=["Qwen", "Kai"],
    )  # fmt: skip


# ------------------------------------------------------------------ section 7


def collect_validation(tf_val: Mapping[int, Any], runs: Mapping[int, Any], kai_run: Mapping[str, Any]) -> Selection:
    """The common validation set of section 7: model -> validation (probs, labels) + test probabilities.

    Returns:
        {model: {"val": (probs, y), "test": probs, "idx": validation indices}}.
    """
    dr = _route()
    sel: Selection = {
        f"TF-IDF k={VAL_K}": {
            "val": (tf_val[VAL_K]["val"], dr["train_y"][tf_val[VAL_K]["val_idx"]]),
            "test": tf_val[VAL_K]["probs"],
            "idx": tf_val[VAL_K]["val_idx"],
        }
    }
    r = runs.get(VAL_K)
    if r is not None and r.get("val") is not None:
        sel[f"ModernBERT k={VAL_K}"] = {
            "val": (r["val"], dr["train_y"][r["val_idx"]]),
            "test": r["probs"],
            "idx": r["val_idx"],
        }
    if kai_run.get("val") is not None:
        sel[KAI] = {
            "val": (kai_run["val"], dr["train_y"][kai_run["val_idx"]]),
            "test": kai_run["route"]["probs"],
            "idx": kai_run["val_idx"],
        }
    for m, d in sel.items():
        print(f"{m:<22} validation: {len(d['val'][1]):4d} training items | test: {len(d['test'])} items")
    if len(sel) == 1:
        print("(results mode or no live GPU models: the TODOs of section 7 run on TF-IDF alone)")
    return sel


def show_calibration(ece_fn: Callable[[FloatArray, np.ndarray, int], float]) -> None:
    ece = todo("7.1", ece_fn, ref_ece)
    y = _route()["test_y"]
    items = [
        (m, p, y[: len(p)])
        for (task, m), p in SESSION.probs.items()
        if task == "route" and any(s in m for s in ("3010", "k=150", "k=32", "Kai", "Qwen"))
    ]
    plot_reliability(items, ece)
    scoreboard(
        "route",
        cols=["model", "n_train", "n", "acc", "ece", "sel_acc80", "none_recall", "none_precision", "p50_ms", "source"],
        with_static=True,
    )  # fmt: skip


def show_thresholds(sel: Selection, cost_fn: Callable[..., float], best_fn: Callable[..., float]) -> dict[str, float]:
    """Choose a threshold per model on VALIDATION, then evaluate it ONCE on test.

    Returns:
        {model: threshold}.
    """
    cost, best = todo("7.2", cost_fn, ref_policy_cost), todo("7.2", best_fn, ref_best_threshold)
    thresholds = {m: best(*d["val"], GRID) for m, d in sel.items()}
    plot_threshold_costs(sel, cost, thresholds)
    rows = []
    for m, d in sel.items():
        y = _route()["test_y"][: len(d["test"])]
        for name, t in (("always answer", 0.0), ("threshold from validation", thresholds[m])):
            rows.append({
                "model": m, "policy": name, "t": t, "n_test": len(y), "cost": cost(d["test"], y, t),
                "handed_to_human": float((d["test"].max(1) < t).mean()),
            })  # fmt: skip
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    return thresholds


# ------------------------------------------------------------------ section 8


def load_label_candidates() -> pd.DataFrame:
    """Test items where three or more models of our reference run confidently disagree with the gold label."""
    text = resources.files("text_classification_workshop.resources").joinpath("label_error_candidates.csv").read_text()
    return pd.read_csv(io.StringIO(text))


def show_label_candidates() -> None:
    """Print the first 10 routing candidates."""
    cands = load_label_candidates()
    route_c = cands[cands.task == "route"].reset_index(drop=True)
    test_text = _route()["test_text"]
    match = [str(test_text[i])[:60] == str(t)[:60] for i, t in zip(route_c.i, route_c.text, strict=True)]
    print(
        f"routing candidates: {len(route_c)} | spam candidates: {(cands.task == 'spam').sum()} | "
        f"text matches your test set: {sum(match)}/{len(match)}"
    )
    with pd.option_context("display.max_colwidth", 90, "display.width", 250):
        print(route_c[["i", "text", "gold", "majority_pred", "n_models"]].head(10).to_string(index=False))


def report_label_error_audit(verdict: Mapping[int, str] | None) -> None:
    cands = load_label_candidates()
    route_c = cands[cands.task == "route"].reset_index(drop=True)
    verdict = need(verdict, "8.1", lambda: {int(i): "ambiguous" for i in route_c.i[:10]})
    counts = pd.Series(verdict).value_counts().to_dict()
    bad = (counts.get("model", 0) + 0.5 * counts.get("ambiguous", 0)) / max(len(verdict), 1) * len(route_c)
    print(
        "verdicts:", counts, f"-> about {bad:.0f} of the {len(route_c)} candidates have a wrong or arguable gold label"
    )
    print(
        f"=> rough accuracy ceiling on the 500 routing test items: {1 - bad / len(_route()['test_y']):.3f} "
        "(an upper bound: unflagged label errors lower it further)"
    )
    accs = [0.0]
    for (t, _), r in [*SESSION.scores.items(), *STATIC.items()]:
        acc = r.get("acc")
        if t == "route" and isinstance(acc, float):
            accs.append(acc)
    print(f"best routing accuracy, live or reference: {max(accs):.3f}")
    print("\nspam candidates (all gold = ham, models say spam):")
    for _, r in cands[cands.task == "spam"].iterrows():
        print(f"   i={r.i:<4d} {r.text.split(chr(10))[0][:90]}")


# ------------------------------------------------------------------ section 9 and Extra


def show_final_scoreboard() -> pd.DataFrame:
    cols = [
        "task",
        "model",
        "n_train",
        "n",
        "acc",
        "macro_f1",
        "ece",
        "sel_acc80",
        "none_recall",
        "p50_ms",
        "order_flip",
        "source",
    ]
    return scoreboard(cols=cols, with_static=True)


def show_recommendation(rec: Mapping[str, tuple[str, str]] | None, guess: Mapping[str, str]) -> None:
    for s, (m, why) in need(rec, "9.1", {}).items():
        print(f"{s[:62]:<62} -> {m:<38} | {why}")
    print("\nyour guess in section 2:", guess)


def show_temperature_scaling(sel: Selection) -> None:
    for m, d in sel.items():
        t = fit_temp(*d["val"])
        y = _route()["test_y"][: len(d["test"])]
        print(
            f"{m:<22} T={t:.1f} (fitted on validation) | test ECE {ece_score(d['test'], y):.3f} -> "
            f"{ece_score(apply_temp(d['test'], t), y):.3f} | "
            f"accuracy unchanged: {(d['test'].argmax(1) == y).mean():.3f}"
        )


def _run_cascade(pf: FloatArray, pk: FloatArray, y: np.ndarray, t: float) -> tuple[float, float]:
    escalated = pf.max(1) < t
    pred = np.where(escalated, pk.argmax(1), pf.argmax(1))
    return float((pred == y).mean()), float(escalated.mean())


def show_cascade(
    fast_name: str,
    fast_val: FloatArray,
    fast_val_idx: ArrayLike,
    fast_test: FloatArray,
    kai_run: Mapping[str, Any],
    err_cost: float = 1.0,
    esc_cost: float = 0.3,
) -> None:
    """The fast model answers when it is confident, else Kai.

    The threshold minimises err_cost x errors + esc_cost x escalations on VALIDATION.
    """
    pos = {int(i): j for j, i in enumerate(np.asarray(fast_val_idx))}
    common = [(pos[int(i)], j) for j, i in enumerate(kai_run["val_idx"]) if int(i) in pos]
    if len(common) < 30:  # noqa: PLR2004
        print(f"too few shared validation items ({len(common)})")
        return
    a, b = map(np.array, zip(*common, strict=True))
    fv, kv = fast_val[a], kai_run["val"][b]
    vy = _route()["train_y"][np.asarray(kai_run["val_idx"])[b]]
    rows = []
    for t in GRID:
        val_acc, escalated = _run_cascade(fv, kv, vy, t)
        rows.append(
            {
                "t": t,
                "val_acc": val_acc,
                "escalated": escalated,
                "objective": err_cost * (1 - val_acc) + esc_cost * escalated,
            }
        )
    best = min(rows, key=lambda r: r["objective"])
    print(f"validation ({len(common)} items), a few thresholds:")
    display_table(pd.DataFrame([r for r in rows if r["t"] in {0.0, 0.3, 0.5, 0.7, 0.9} or r is best]).round(3))
    kai_test = kai_run["route"]["probs"]
    n = len(kai_test)
    y = _route()["test_y"][:n]
    ft = fast_test[:n]
    acc, esc = _run_cascade(ft, kai_test, y, best["t"])
    lat_fast = 22.0 if "Modern" in fast_name else 2.0
    print(
        f"chosen t={best['t']:.2f} (validation) -> TEST on {n} items: "
        f"{fast_name} alone {(ft.argmax(1) == y).mean():.3f} | "
        f"Kai alone {(kai_test.argmax(1) == y).mean():.3f} | cascade {acc:.3f} | {100 * esc:.0f}% escalated to Kai | "
        f"mean latency ~{lat_fast + esc * kai_run['route']['p50_ms']:.0f} ms"
    )
