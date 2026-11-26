"""Task definitions, option lists, the test-set fingerprint, subsets and the zero-shot prediction harness."""

import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike

from text_classification_workshop.config import EXPECTED_TEST_MD5, VAL_K
from text_classification_workshop.data import Record, load_json
from text_classification_workshop.metrics import softmax
from text_classification_workshop.session import SESSION, FloatArray, IntArray, Option, Task

type ZeroShotFn = Callable[[Sequence[str], list[Option], str], ArrayLike]

SPAM_Q = "Is this email spam (unsolicited bulk, promotional, phishing or scam) or a legitimate email (ham)?"
SPAM_OPTIONS: list[Option] = [
    {
        "name": "ham",
        "description": "Legitimate email: personal, work-related or expected business correspondence, "
        "including legitimate newsletters.",
    },
    {"name": "spam", "description": "Spam: unsolicited bulk, promotional, phishing or scam email."},
]
ROUTE_Q = "Which agent should handle this customer message? Choose 'none' if no agent fits."


def rec_json(r: Record) -> str:
    """A spam record as the JSON state a zero-shot model gets."""
    return json.dumps({"subject": r["subject"], "body": r["body"]}, ensure_ascii=False)


def flat_text(r: Record) -> str:
    """A spam record as flat text for TF-IDF and ModernBERT."""
    return "subject: " + r["subject"] + "\nbody: " + r["body"]


def load_tasks() -> dict[str, Task]:
    """Load both tasks from the JSON files in the session data directory and store them in the session.

    Returns:
        {"spam": Task, "route": Task}.
    """
    data_dir = SESSION.data_dir
    sp_tr, sp_te = load_json(data_dir / "spam_train.json"), load_json(data_dir / "spam_test.json")
    rt, meta = load_json(data_dir / "route_data.json"), load_json(data_dir / "route_meta.json")
    labels = meta["labels"]
    route_options: list[Option] = [
        {"name": n, "description": d} for n, d in zip(labels, meta["descriptions"], strict=True)
    ]

    def column(rows: list[Record], key: str) -> list:
        return [r[key] for r in rows]

    SESSION.tasks = {
        "spam": Task(
            labels=["ham", "spam"], none_idx=None, question=SPAM_Q, options=SPAM_OPTIONS, perm=[1, 0],
            train_states=list(map(rec_json, sp_tr)), train_text=list(map(flat_text, sp_tr)),
            train_y=np.array(column(sp_tr, "y")),
            test_states=list(map(rec_json, sp_te)), test_text=list(map(flat_text, sp_te)),
            test_y=np.array(column(sp_te, "y")),
        ),
        "route": Task(
            labels=labels, none_idx=len(labels) - 1, question=ROUTE_Q, options=route_options, perm=meta["perm"],
            train_states=column(rt["train_full"], "text"), train_text=column(rt["train_full"], "text"),
            train_y=np.array(column(rt["train_full"], "y")),
            few_text=column(rt["train_few"], "text"), few_y=np.array(column(rt["train_few"], "y")),
            test_states=column(rt["test"], "text"), test_text=column(rt["test"], "text"),
            test_y=np.array(column(rt["test"], "y")),
        ),
    }  # fmt: skip
    for name, task in SESSION.tasks.items():
        print(
            name, "| labels:", len(task["labels"]), "| train", len(task["train_text"]), "| test", len(task["test_text"])
        )
    return SESSION.tasks


def load_route_meta() -> dict:
    return load_json(SESSION.data_dir / "route_meta.json")


# ------------------------------------------------------------------ data checks


def compute_test_md5(task: Task) -> str:
    """Fingerprint of a test set (states + labels). Uses the stdlib `json` serialisation of the reference runs."""
    payload = json.dumps([list(task["test_states"]), [int(v) for v in task["test_y"]]], ensure_ascii=False)
    return hashlib.md5(payload.encode("utf-8"), usedforsecurity=False).hexdigest()


def check_test_sets() -> None:
    """Compare the test-set fingerprints with the reference runs."""
    for name in ("spam", "route"):
        got, expected = compute_test_md5(SESSION.get_task(name)), EXPECTED_TEST_MD5.get(name)
        if expected is None:
            print(f"{name:<5} test set md5 {got}   (organisers: copy into EXPECTED_TEST_MD5)")
        elif got == expected:
            print(f"{name:<5} test set md5 {got}   same as the reference test set")
        else:
            print(
                "!" * 100 + f"\n!! WARNING: the {name} test set fingerprint differs from the reference (md5 {got}, "
                f"expected {expected}).\n!! The library versions may serialise the data differently, or the data "
                "really changed. Look at the TF-IDF check\n!! in section 3: if it prints 'same' for all three "
                "accuracies, the test sets are the reference ones.\n" + "!" * 100
            )


# ------------------------------------------------------------------ subsets and validation items


def ref_subset_k(task: Task, k: int, none_per_k: int = 2) -> IntArray:
    """Reference label-curve subset: the first k training items of every agent + the first 2k `none` items."""
    y = np.asarray(task["train_y"])
    idx: list[int] = []
    for c in range(len(task["labels"])):
        rows = np.where(y == c)[0]
        idx += list(rows[: (none_per_k * k if c == task["none_idx"] else k)])
    return np.array(sorted(int(i) for i in idx))


def leftover(task: Task, idx: ArrayLike) -> IntArray:
    """Training items NOT used for fitting: candidates for a validation set."""
    return np.setdiff1d(np.arange(len(task["train_y"])), np.asarray(idx, int))


def val_items(n: int, train_idx: ArrayLike | None = None) -> IntArray:
    """THE validation set of section 7, shared by all models.

    A fixed random order (seed 0) of the routing training items outside the reference k=32 subset, minus anything
    in `train_idx`; the first n.

    Returns:
        Indices into the routing training set.
    """
    task = SESSION.get_task("route")
    rng = np.random.RandomState(SESSION.seed)
    pool = rng.permutation(leftover(task, ref_subset_k(task, VAL_K)))
    if train_idx is not None:
        pool = pool[~np.isin(pool, np.asarray(train_idx, int))]
    return pool[:n]


# ------------------------------------------------------------------ zero-shot harness


def predict_canonical(
    fn: ZeroShotFn, states: Sequence[str], options: list[Option], question: str, perm: Sequence[int], bs: int = 16
) -> FloatArray:
    """Show the options to `fn` in the order `perm` and map its probabilities back to the canonical label order.

    `fn(states, options_in_given_order, question)` returns (n, K) probabilities.

    Returns:
        (n, K) probabilities in the canonical label order.
    """
    k = len(options)
    out = np.zeros((len(states), k))
    shown = [options[i] for i in perm]
    for i in range(0, len(states), bs):
        p = np.asarray(fn(states[i : i + bs], shown, question), dtype=float)
        p /= np.clip(p.sum(1, keepdims=True), 1e-12, None)
        block = np.zeros((len(p), k))
        block[:, list(perm)] = p
        out[i : i + len(p)] = block
    return out


def run_zero_shot(
    fn: ZeroShotFn,
    task_name: str,
    states: Sequence[str],
    perm: Sequence[int] | None = None,
    options: list[Option] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """One item per call, so the time per item is the batch=1 latency.

    Returns:
        (probabilities, milliseconds per item).
    """
    task = SESSION.get_task(task_name)
    perm = task["perm"] if perm is None else perm
    options = options or task["options"]
    out, ms = [], []
    for s in states:
        t = time.perf_counter()
        out.append(predict_canonical(fn, [s], options, task["question"], perm, bs=1)[0])
        ms.append((time.perf_counter() - t) * 1000)
    return np.array(out).reshape(len(states), len(options)), np.array(ms)


def timed_zero_shot(fn: ZeroShotFn, task_name: str, states: Sequence[str]) -> dict:
    t0 = time.time()
    p, ms = run_zero_shot(fn, task_name, states)
    p50 = float(np.percentile(ms, 50))
    print(f"   {task_name}: {len(states)} test items in {time.time() - t0:.0f} s (p50 {p50:.0f} ms per item)")
    return {"probs": p, "p50_ms": p50}


def toy_decision(states: Sequence[str], options: list[Option], question: str) -> FloatArray:  # noqa: ARG001
    """A CPU stand-in "decision model" for results mode. Not a real model: it only gives the probes some data.

    Score = word overlap between the state and each option's name + description, plus a small bonus for options
    shown early (a deliberate position bias).

    Returns:
        (n, K) probabilities in the given option order.
    """
    option_words = [
        set(re.findall(r"\w+", (o["name"].replace("_", " ") + " " + o["description"]).lower())) for o in options
    ]
    position_bonus = 0.5 * np.linspace(1, 0, len(options))  # breaks ties in favour of the options shown first
    out = []
    for s in states:
        words = set(re.findall(r"\w+", str(s).lower()))
        scores = np.array([len(words & ow) for ow in option_words], float) + position_bonus
        out.append(softmax(scores * 1.5))
    return np.array(out)
