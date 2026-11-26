"""Self-checks of the exercises (TODOs). They print [ok] or a hint and never stop the notebook.

Each check raises NotImplementedError when the participant's function is not filled in yet: `try_check` turns that
into a short note.
"""

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import f1_score

from text_classification_workshop.config import GRID
from text_classification_workshop.guards import check, is_unfilled
from text_classification_workshop.metrics import ece_score
from text_classification_workshop.session import SESSION, Option, Task
from text_classification_workshop.tasks import ref_subset_k

# Self-check thresholds and toy inputs are magic values by nature.
# ruff: noqa: PLR2004


def _sklearn_macro_f1(y: ArrayLike, p: ArrayLike, n_classes: int) -> float:
    return float(f1_score(y, p, average="macro", labels=list(range(n_classes)), zero_division=0))


def check_macro_f1(fn: Callable[[ArrayLike, ArrayLike, int], float]) -> None:
    """TODO 3.1."""
    rng = np.random.RandomState(1)
    for k, n in ((2, 50), (21, 300)):
        y, p = rng.randint(k, size=n), rng.randint(k, size=n)
        got = fn(y, p, k)
        if is_unfilled(got):
            raise NotImplementedError
        expected = _sklearn_macro_f1(y, p, k)
        check(
            got is not None and abs(got - expected) < 1e-9,
            f"K={k}: equals sklearn's macro-F1 ({got or 0:.4f})",
            f"K={k}: your value {got} differs from sklearn's {expected:.4f}. Classes that never occur count as F1 = 0.",
        )


def check_subsets(fn: Callable[[Task, int], ArrayLike]) -> None:
    """TODO 4.1."""
    dr = SESSION.get_task("route")
    s8, s32 = fn(dr, 8), fn(dr, 32)
    if is_unfilled(s8):
        raise NotImplementedError
    s8, s32 = np.asarray(s8), np.asarray(s32)
    y = dr["train_y"]
    agents = [c for c in range(len(dr["labels"])) if c != dr["none_idx"]]
    per_agent = [int((y[s8] == c).sum()) for c in agents]
    check(len(set(s8.tolist())) == len(s8), "no duplicates", "the subset contains the same item twice")
    check(
        all(p == min(8, int((y == c).sum())) for p, c in zip(per_agent, agents, strict=True)),
        "k=8: exactly 8 items for every agent",
        f"k=8: items per agent are {sorted(set(per_agent))} - each agent needs exactly k",
    )
    check(
        set(s8.tolist()) <= set(s32.tolist()),
        "nested: the k=8 subset is inside the k=32 subset",
        "make bigger k contain smaller k",
    )
    check(
        np.array_equal(np.sort(np.asarray(fn(dr, 8))), np.sort(s8)),
        "reproducible",
        "two calls give different subsets: no unseeded randomness",
    )
    n_none = int((y[s32] == dr["none_idx"]).sum())
    same = np.array_equal(np.sort(s32), ref_subset_k(dr, 32))
    print(
        f"  k=32: {len(s32)} items, {n_none} of them `none` ({100 * n_none / len(s32):.0f}%; the full training set has "
        f"{100 * (y == dr['none_idx']).mean():.0f}% `none`) | same as our reference subset: {same}"
    )


def check_softmax(fn: Callable[[np.ndarray], tuple[ArrayLike, ArrayLike]]) -> None:
    """TODO 4.2."""
    out = fn(np.array([[1.0, 2.0, 3.0], [1000.0, 1001.0, 0.0]]))
    if is_unfilled(out):
        raise NotImplementedError
    p, pred = out
    p = np.asarray(p, float)
    check(
        p.shape == (2, 3) and np.all(np.isfinite(p)),
        "finite, shape (2, 3) - even for logits of 1000",
        "overflow? subtract the row maximum before exp",
    )
    check(np.allclose(p.sum(1), 1), "every row sums to 1", "each row must sum to 1")
    check(
        list(np.asarray(pred)) == [2, 1],
        "predictions = argmax",
        "the prediction is the column with the largest probability",
    )
    q, _ = fn(np.array([[1.0, 2.0, 3.0]]) + 50)
    check(
        np.allclose(np.asarray(q)[0], p[0]),
        "adding a constant to all logits changes nothing",
        "softmax(z + c) must equal softmax(z)",
    )


def check_flip(fn: Callable[[ArrayLike, ArrayLike], dict[str, float]]) -> None:
    """TODO 5.1."""
    a = np.eye(4)[[0, 1, 2, 3]] * 0.7 + 0.075
    b = a.copy()
    b[3] = np.roll(b[3], 1)
    r = fn(a, b)
    if is_unfilled(r):
        raise NotImplementedError
    check(
        isinstance(r, dict) and abs(r.get("flip_rate", -1) - 0.25) < 1e-9,
        "toy example: 1 of 4 predictions flips -> 0.25",
        "flip_rate should be the share of rows whose argmax differs (expected 0.25 here)",
    )
    check(
        isinstance(r, dict) and {"conf_flipped", "conf_stable"} <= set(r),
        "returns conf_flipped and conf_stable",
        "also return the two mean confidences",
    )


def check_opaque(fn: Callable[[list[Option]], list[Option]]) -> None:
    """TODO 5.2."""
    options = SESSION.get_task("route")["options"]
    o = fn(options)
    if is_unfilled(o):
        raise NotImplementedError
    check(len(o) == len(options), "same number of options", "keep every option")
    check(
        all(a["description"] == b["description"] for a, b in zip(o, options, strict=False)),
        "descriptions unchanged",
        "keep every description",
    )
    check(
        o[-1]["name"] == "none" and all(a["name"] != b["name"] for a, b in zip(o[:-1], options[:-1], strict=False)),
        "agent names replaced, `none` kept",
        "rename every agent, keep `none`",
    )
    check(len({a["name"] for a in o}) == len(o), "names are unique", "option names must be unique")


def check_prompt(fn: Callable[[str, list[Option], str], str]) -> None:
    """TODO 6.1."""
    dr = SESSION.get_task("route")
    opts = [dr["options"][i] for i in dr["perm"]]
    p = fn("STATE-XYZ", opts, dr["question"])
    if is_unfilled(p):
        raise NotImplementedError
    check(
        ("A. " + opts[0]["name"]) in p and ("U. " + opts[20]["name"]) in p,
        "options lettered A ... U, each with its name",
        "write one line per option: 'A. <name>: <description>', 'B. ...' (use LETTERS)",
    )
    check(opts[5]["description"][:40] in p, "descriptions included", "include each option's description")
    check(
        "STATE-XYZ" in p and dr["question"] in p,
        "question and input included",
        "the prompt needs the question and the input (state)",
    )
    check(
        "letter" in p.lower().split("state-xyz")[-1],
        "ends with the answer instruction (after the input)",
        "end with an instruction to answer with ONE letter",
    )
    print("\n--- your prompt for the first TRAINING message (first 400 / last 200 characters) ---")
    q = fn(dr["train_states"][0], opts, dr["question"])
    print(q[:400], "\n...\n", q[-200:])


def check_letter_probs(fn: Callable[[np.ndarray, Sequence[int]], ArrayLike]) -> None:
    """TODO 6.2."""
    rng = np.random.RandomState(0)
    lg = rng.randn(3, 50) * 3
    ids = [7, 3, 11]
    p = fn(lg, ids)
    if is_unfilled(p):
        raise NotImplementedError
    p = np.asarray(p, float)
    check(
        p.shape == (3, 3),
        "shape (n_items, n_options) = (3, 3)",
        "keep only the columns of the option letters: shape (3, 3)",
    )
    check(
        np.allclose(p.sum(1), 1),
        "rows sum to 1 over the options",
        "renormalise over the option letters only (softmax over those columns)",
    )
    check(
        np.array_equal(p.argmax(1), lg[:, ids].argmax(1)),
        "the most likely letter wins",
        "column j must belong to letter_ids[j]",
    )


def check_ece(fn: Callable[[np.ndarray, np.ndarray, int], float]) -> None:
    """TODO 7.1."""
    rng = np.random.RandomState(0)
    p = rng.dirichlet(np.ones(5), size=400)
    y = rng.randint(5, size=400)
    got = fn(p, y, 15)
    if is_unfilled(got):
        raise NotImplementedError
    expected = ece_score(p, y, 15)
    check(
        abs(got - expected) < 1e-9,
        f"matches the reference ECE ({got:.4f}) on random data",
        f"your ECE {got:.4f} differs from the reference {expected:.4f}: "
        "bins (lo, hi], weight = share of items in the bin",
    )
    check(
        abs(fn(np.eye(5)[y], y, 15)) < 1e-9,
        "a perfectly confident, always-correct model has ECE 0",
        "ECE must be 0 when confidence = accuracy = 1",
    )


def check_policy(
    cost_fn: Callable[[np.ndarray, np.ndarray, float], float],
    best_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
) -> None:
    """TODO 7.2."""
    p = np.array([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.55, 0.45]])
    y = np.array([0, 1, 1, 0])
    c0 = cost_fn(p, y, 0.0)
    if is_unfilled(c0):
        raise NotImplementedError
    check(
        abs(c0 - 5 * 1 / 4) < 1e-9,
        "t=0 (always answer): 1 wrong of 4 -> 1.25",
        "with t=0 nothing goes to a human: cost = 5 x share wrong",
    )
    check(
        abs(cost_fn(p, y, 0.99) - 1.0) < 1e-9,
        "t=0.99: everything goes to a human -> 1.0",
        "below the threshold every message costs COSTS['handoff']",
    )
    t = best_fn(p, y, GRID)
    check(t in GRID, f"best_threshold returns a value from the grid ({t:.2f})", "return one of the grid values")
