"""Download Enron-Spam and Banking77 and build both workshop tasks.

The code and the seed are the same as in the reference runs: the test-set md5 check in `tasks.py` relies on it.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.svm import LinearSVC

from text_classification_workshop.config import CFG, TaskConfig
from text_classification_workshop.session import SESSION

type Record = dict[str, Any]

SPAM_DATASET = "SetFit/enron_spam"
BANKING77_DATASETS = ("PolyAI/banking77", "mteb/banking77", "legacy-datasets/banking77")
_SPAM_KEYWORDS = re.compile(
    r"viagra|cialis|free|click here|offer|winner|mortgage|pills|\$\d|% off|unsubscribe", re.IGNORECASE
)


def dump_json(obj: Any, path: Path) -> None:  # noqa: ANN401 - any JSON-like object with numpy scalars
    with path.open("w") as f:
        json.dump(obj, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(path: Path) -> Any:  # noqa: ANN401 - parsed JSON
    with path.open() as f:
        return json.load(f)


# ------------------------------------------------------------------ task A: spam


def _md5_key(df: pd.DataFrame) -> pd.Series:
    text = (df["subject"] + "\n" + df["body"]).str.strip().str.lower()
    return text.map(lambda s: hashlib.md5(s.encode(), usedforsecurity=False).hexdigest())


def build_spam(
    tr: pd.DataFrame, te: pd.DataFrame, cfg: TaskConfig = CFG, seed: int = 0
) -> tuple[list[Record], list[Record]]:
    """Build the spam task: a balanced training set and a 10%-spam test set, half of it "hard".

    `tr` and `te` are DataFrames with the columns subject, body, y (1 = spam).

    Returns:
        (train_records, test_records).
    """
    tr = tr.assign(k=_md5_key(tr)).drop_duplicates("k")
    te = te.assign(k=_md5_key(te)).drop_duplicates("k")
    te = te[~te.k.isin(set(tr.k))]

    def sample_class(df: pd.DataFrame, y: int, n: int) -> pd.DataFrame:
        d = df[df.y == y]
        return d.sample(min(n, len(d)), random_state=seed)

    n_spam = round(cfg.spam_train * cfg.spam_train_spam_ratio)
    train = pd.concat([sample_class(tr, 1, n_spam), sample_class(tr, 0, cfg.spam_train - n_spam)])
    train = train.sample(frac=1, random_state=seed)

    # cheap auxiliary model on rows NOT used for training: used only to find "hard" test items
    aux = tr.drop(train.index)
    aux = aux.sample(min(5000, len(aux)), random_state=seed)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=100000)
    clf = LogisticRegression(max_iter=500, C=5).fit(vec.fit_transform(aux.subject + " " + aux.body), aux.y)
    te = te.assign(p=clf.predict_proba(vec.transform(te.subject + " " + te.body))[:, 1])
    te["margin"] = (te.p - 0.5).abs()

    n_spam_test = round(cfg.spam_test * cfg.spam_test_spam_ratio)
    parts = []
    for y, n in ((1, n_spam_test), (0, cfg.spam_test - n_spam_test)):
        d = te[te.y == y]
        hard = d.nsmallest(round(n * cfg.spam_hard_frac), "margin")
        rest = d.drop(hard.index)
        parts += [hard, rest.sample(min(max(n - len(hard), 0), len(rest)), random_state=seed)]
    test = pd.concat(parts).sample(frac=1, random_state=seed)
    cols = ["subject", "body", "y"]
    return train[cols].to_dict("records"), test[cols].to_dict("records")


def normalize_spam_frame(df: pd.DataFrame, max_body_chars: int = CFG.spam_max_body_chars) -> pd.DataFrame:
    """Map the Enron-Spam columns to subject, body, y (1 = spam)."""
    df = df.copy()
    if "subject" in df.columns and "message" in df.columns:
        subj = df["subject"].fillna("").astype(str)
        body = df["message"].fillna("").astype(str)
    else:
        txt = df["text"].fillna("").astype(str)
        subj = txt.str.split("\n").str[0].str.slice(0, 200)
        body = txt
    if "label_text" in df.columns:
        y = (df["label_text"].astype(str).str.lower().str.strip() == "spam").astype(int)
    else:
        y = df["label"].astype(int)
    return pd.DataFrame({"subject": subj.values, "body": body.str.slice(0, max_body_chars).values, "y": y.values})


def _load_spam_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    from datasets import load_dataset  # noqa: PLC0415 - slow import, only needed to build the data

    ds = load_dataset(SPAM_DATASET)
    print(ds)
    tr_df = normalize_spam_frame(cast(pd.DataFrame, ds["train"].to_pandas()))
    if "test" in ds:
        te_df = normalize_spam_frame(cast(pd.DataFrame, ds["test"].to_pandas()))
    else:
        te_df = tr_df.sample(frac=0.2, random_state=0)
        tr_df = tr_df.drop(te_df.index)

    # sanity check of the label mapping (the dataset card does not document it): spam should be more "spammy"
    for cls in (0, 1):
        sub = tr_df[tr_df.y == cls]
        print("label", cls, f"n={len(sub)}", f"spam-keyword rate={sub.body.str.contains(_SPAM_KEYWORDS).mean():.2f}")
        for s in sub.subject.head(3):
            print("    e.g.:", s[:90])
    spam_rate, ham_rate = (tr_df[tr_df.y == c].body.str.contains(_SPAM_KEYWORDS).mean() for c in (1, 0))
    if "label_text" not in ds["train"].column_names and spam_rate < ham_rate:
        print("!! label 1 looks LESS spammy than label 0 - flipping labels")
        tr_df["y"] = 1 - tr_df["y"]
        te_df["y"] = 1 - te_df["y"]
    return tr_df, te_df


# ------------------------------------------------------------------ task B: routing


def humanize(name: str) -> str:
    return name.replace("_", " ").replace("-", " ").strip()


def build_route(
    trn: pd.DataFrame, tst: pd.DataFrame, names: list[str], cfg: TaskConfig = CFG, seed: int = 0
) -> tuple[dict[str, list[Record]], dict[str, Any]]:
    """Build the routing task: the most mutually confusable intents become agents, the rest become `none`.

    `trn` and `tst` are DataFrames with the columns text, label (int index into `names`).

    Returns:
        ({train_full, train_few, test}, meta with labels, descriptions, option order and confusable pairs).
    """
    rng = np.random.RandomState(seed)
    k0 = len(names)
    x = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(trn.text)
    pred = cross_val_predict(LinearSVC(C=1.0), x, trn.label.values, cv=3)
    confusions = np.zeros((k0, k0))
    for a, b in zip(trn.label.values, pred, strict=True):
        if a != b:
            confusions[a, b] += 1
    sym = confusions + confusions.T
    i, j = np.unravel_index(sym.argmax(), sym.shape)
    sel = [int(i), int(j)]
    while len(sel) < cfg.n_classes:
        sc = sym[:, sel].sum(1).astype(float)
        sc[sel] = -1
        sel.append(int(sc.argmax()))
    top_pairs = sorted(((sym[a, b], names[a], names[b]) for a in sel for b in sel if a < b), reverse=True)[:8]

    rest = [c for c in range(k0) if c not in sel]
    rng.shuffle(rest)
    n_tr = round(0.7 * len(rest))
    oos_tr, oos_te = rest[:n_tr], rest[n_tr:]

    agents = sorted(sel, key=lambda c: names[c])
    labels = [names[c] for c in agents] + ["none"]
    label_of = {c: k for k, c in enumerate(agents)}
    none_label = len(agents)

    def sample_rows(df: pd.DataFrame, c: int, n: int) -> pd.DataFrame:
        d = df[df.label == c]
        return d.sample(min(n, len(d)), random_state=seed)

    def pack(df: pd.DataFrame, label: int) -> list[Record]:
        return [{"text": t, "y": int(label)} for t in df.text.tolist()]

    train_full: list[Record] = []
    train_few: list[Record] = []
    test: list[Record] = []
    for c in agents:
        train_full += pack(sample_rows(trn, c, cfg.max_train_per_class), label_of[c])
        train_few += pack(sample_rows(trn, c, cfg.fewshot_k), label_of[c])
        test += pack(sample_rows(tst, c, cfg.test_per_class), label_of[c])
    tr_oos = trn[trn.label.isin(oos_tr)]
    train_full += pack(tr_oos.sample(min(cfg.none_train, len(tr_oos)), random_state=seed), none_label)
    train_few += pack(tr_oos.sample(min(cfg.fewshot_none, len(tr_oos)), random_state=seed + 1), none_label)
    te_oos = tst[tst.label.isin(oos_te)]
    test += pack(te_oos.sample(min(cfg.none_test, len(te_oos)), random_state=seed), none_label)
    rng.shuffle(test)  # ty: ignore[invalid-argument-type] - numpy shuffles a list in place; keeps the reference order

    descriptions = []
    for c in agents:
        examples = trn[trn.label == c].text.sample(2, random_state=seed).tolist()
        quoted = " | ".join(f'"{e}"' for e in examples)
        descriptions.append(f"Handles customer requests about {humanize(names[c])}. Examples: {quoted}")
    descriptions.append("The message does not match any listed agent (out of scope or unrelated).")
    meta = {
        "labels": labels,
        "descriptions": descriptions,
        "perm": [int(p) for p in rng.permutation(len(labels))],
        "top_confusable_pairs": [(float(a), b, c) for a, b, c in top_pairs],
        "oos_train_intents": [names[c] for c in oos_tr],
        "oos_test_intents": [names[c] for c in oos_te],
    }
    return {"train_full": train_full, "train_few": train_few, "test": test}, meta


def _load_banking77() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    from datasets import load_dataset  # noqa: PLC0415 - slow import, only needed to build the data

    last_error: Exception | None = None
    for repo in BANKING77_DATASETS:
        try:
            b77 = load_dataset(repo)
            break
        except Exception as e:
            last_error = e
            print("could not load", repo, "->", type(e).__name__, str(e)[:120])
    else:
        raise RuntimeError(f"Banking77 not loadable: {last_error}")
    print("banking77 from", repo, b77)

    features = b77["train"].features
    if "label" in features and hasattr(features["label"], "names"):
        names = list(features["label"].names)
        frames = [pd.DataFrame({"text": d["text"], "label": d["label"]}) for d in (b77["train"], b77["test"])]
    elif "label_text" in b77["train"].column_names:
        names = sorted(set(b77["train"]["label_text"]))
        index = {n: i for i, n in enumerate(names)}
        frames = [
            pd.DataFrame({"text": d["text"], "label": [index[x] for x in d["label_text"]]})
            for d in (b77["train"], b77["test"])
        ]
    else:
        print("!! no intent names available - using intent_<id>; descriptions will be weaker")
        names = [f"intent_{i}" for i in range(int(max(b77["train"]["label"])) + 1)]
        frames = [pd.DataFrame({"text": d["text"], "label": d["label"]}) for d in (b77["train"], b77["test"])]
    trn, tst = frames
    print(len(names), "intents | train", len(trn), "| test", len(tst))
    return trn, tst, names


# ------------------------------------------------------------------ both tasks


def download_and_build_tasks(data_dir: Path | None = None, cfg: TaskConfig = CFG) -> None:
    """Download both datasets, build both tasks with the reference seed and save them as JSON.

    The files go to `data_dir`, by default the data directory of the session.
    """
    data_dir = data_dir or SESSION.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    tr_df, te_df = _load_spam_frames()
    spam_train, spam_test = build_spam(tr_df, te_df, cfg, seed=cfg.seed)
    dump_json(spam_train, data_dir / "spam_train.json")
    dump_json(spam_test, data_dir / "spam_test.json")
    print(
        f"spam train {len(spam_train)} (spam {100 * np.mean([r['y'] for r in spam_train]):.0f}%) | "
        f"test {len(spam_test)} (spam {100 * np.mean([r['y'] for r in spam_test]):.0f}%)"
    )

    trn, tst, names = _load_banking77()
    route, meta = build_route(trn, tst, names, cfg, seed=cfg.seed)
    dump_json(route, data_dir / "route_data.json")
    dump_json(meta, data_dir / "route_meta.json")
    print(f"agents ({len(meta['labels']) - 1}):", ", ".join(meta["labels"][:-1]))
    print("most confusable pairs among them:")
    for s, a, b in meta["top_confusable_pairs"]:
        print(f"   {a:<40} <-> {b}  (cv errors: {s:.0f})")
    n_none = sum(r["y"] == len(meta["labels"]) - 1 for r in route["test"])
    print(
        f"train_full {len(route['train_full'])} | train_few {len(route['train_few'])} | "
        f"test {len(route['test'])} (none: {n_none})"
    )
