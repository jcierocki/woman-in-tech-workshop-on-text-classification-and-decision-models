"""Both workshop tasks: download, build with the reference code and seed, and check the test-set fingerprints."""

import hashlib
import json
from typing import NotRequired, TypedDict, cast

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.svm import LinearSVC

from text_classification_workshop.reference_run import (
    BANKING77_DATASET,
    CFG,
    DATASET_REVISIONS,
    EXPECTED_TEST_MD5,
    SPAM_DATASET,
    VAL_K,
    TaskConfig,
)

SPAM_QUESTION = "Is this email spam (unsolicited bulk, promotional, phishing or scam) or a legitimate email (ham)?"
ROUTE_QUESTION = "Which agent should handle this customer message? Choose 'none' if no agent fits."


class Option(TypedDict):
    """One answer option of a zero-shot model."""

    name: str
    description: str


class Task(TypedDict):
    """One classification task. States are what zero-shot models get (JSON for spam), texts are for TF-IDF and BERT."""

    name: str
    labels: list[str]
    none_idx: int | None
    question: str
    options: list[Option]
    perm: list[int]  # the order in which zero-shot models see the options
    train_states: list[str]
    train_text: list[str]
    train_y: np.ndarray
    test_states: list[str]
    test_text: list[str]
    test_y: np.ndarray
    few_text: NotRequired[list[str]]
    few_y: NotRequired[np.ndarray]
    confusable_pairs: NotRequired[list[tuple[float, str, str]]]


SPAM_OPTIONS = [
    Option(
        name="ham",
        description="Legitimate email: personal, work-related or expected business correspondence, "
        "including legitimate newsletters.",
    ),
    Option(name="spam", description="Spam: unsolicited bulk, promotional, phishing or scam email."),
]


def build_tasks(cfg: TaskConfig = CFG) -> dict[str, Task]:
    """Download Enron-Spam and Banking77 and build both tasks (~1.5 min)."""
    spam_train, spam_test = build_spam(*_load_enron_spam(cfg), cfg)
    route_splits, route_meta = build_route(*_load_banking77(), cfg)
    tasks = {"spam": _make_spam_task(spam_train, spam_test), "route": _make_route_task(route_splits, route_meta)}
    for task in tasks.values():
        print(
            f"{task['name']:<5} | labels: {len(task['labels'])} | "
            f"train {len(task['train_text'])} | test {len(task['test_text'])}"
        )
    return tasks


def _load_enron_spam(cfg: TaskConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = load_dataset(SPAM_DATASET, revision=DATASET_REVISIONS[SPAM_DATASET])

    def to_frame(split: str) -> pd.DataFrame:
        df = cast(pd.DataFrame, dataset[split].to_pandas())
        is_spam = df["label_text"].astype(str).str.lower().str.strip() == "spam"
        return pd.DataFrame(
            {
                "subject": df["subject"].fillna("").astype(str).values,
                "body": df["message"].fillna("").astype(str).str.slice(0, cfg.spam_max_body_chars).values,
                "y": is_spam.astype(int).values,
            }
        )

    return to_frame("train"), to_frame("test")


def build_spam(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: TaskConfig = CFG) -> tuple[list[dict], list[dict]]:
    """A balanced training set and a 10%-spam test set, half of it "hard" (close to the decision boundary)."""
    seed = cfg.seed
    train_df = train_df.assign(key=_hash_text(train_df)).drop_duplicates("key")
    test_df = test_df.assign(key=_hash_text(test_df)).drop_duplicates("key")
    test_df = test_df[~test_df.key.isin(set(train_df.key))]

    n_spam = round(cfg.spam_train * cfg.spam_train_spam_ratio)
    train = pd.concat(
        [_sample_class(train_df, 1, n_spam, seed), _sample_class(train_df, 0, cfg.spam_train - n_spam, seed)]
    )
    train = train.sample(frac=1, random_state=seed)

    # A cheap model, trained on rows NOT used for training, finds the "hard" test items.
    held_out = train_df.drop(train.index)
    held_out = held_out.sample(min(5000, len(held_out)), random_state=seed)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=100000)
    features = vectorizer.fit_transform(held_out.subject + " " + held_out.body)
    classifier = LogisticRegression(max_iter=500, C=5).fit(features, held_out.y)
    spam_probability = classifier.predict_proba(vectorizer.transform(test_df.subject + " " + test_df.body))[:, 1]
    test_df = test_df.assign(margin=np.abs(spam_probability - 0.5))

    n_spam_test = round(cfg.spam_test * cfg.spam_test_spam_ratio)
    parts = []
    for label, n in ((1, n_spam_test), (0, cfg.spam_test - n_spam_test)):
        candidates = test_df[test_df.y == label]
        hard = candidates.nsmallest(round(n * cfg.spam_hard_frac), "margin")
        rest = candidates.drop(hard.index)
        parts += [hard, rest.sample(min(max(n - len(hard), 0), len(rest)), random_state=seed)]
    test = pd.concat(parts).sample(frac=1, random_state=seed)
    columns = ["subject", "body", "y"]
    return train[columns].to_dict("records"), test[columns].to_dict("records")


def _hash_text(df: pd.DataFrame) -> pd.Series:
    text = (df["subject"] + "\n" + df["body"]).str.strip().str.lower()
    return text.map(lambda s: hashlib.md5(s.encode(), usedforsecurity=False).hexdigest())


def _sample_class(df: pd.DataFrame, label: int, n: int, seed: int) -> pd.DataFrame:
    rows = df[df.y == label]
    return rows.sample(min(n, len(rows)), random_state=seed)


def _load_banking77() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    dataset = load_dataset(BANKING77_DATASET, revision=DATASET_REVISIONS[BANKING77_DATASET])
    names = list(dataset["train"].features["label"].names)
    train, test = (pd.DataFrame({"text": dataset[s]["text"], "label": dataset[s]["label"]}) for s in ("train", "test"))
    return train, test, names


def build_route(
    train_df: pd.DataFrame, test_df: pd.DataFrame, names: list[str], cfg: TaskConfig = CFG
) -> tuple[dict[str, list[dict]], dict]:
    """The `cfg.n_classes` most mutually confusable intents become agents; the other intents become `none`."""
    seed = cfg.seed
    rng = np.random.RandomState(seed)
    n_intents = len(names)
    features = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(train_df.text)
    predicted = cross_val_predict(LinearSVC(C=1.0), features, train_df.label.values, cv=3)
    confusions = np.zeros((n_intents, n_intents))
    for true_label, predicted_label in zip(train_df.label.values, predicted, strict=True):
        if true_label != predicted_label:
            confusions[true_label, predicted_label] += 1
    confusions = confusions + confusions.T  # symmetric: a <-> b counts both directions

    # Greedy: start with the most confused pair, then add the intent most confused with the ones already chosen.
    first, second = np.unravel_index(confusions.argmax(), confusions.shape)
    chosen = [int(first), int(second)]
    while len(chosen) < cfg.n_classes:
        scores = confusions[:, chosen].sum(1)
        scores[chosen] = -1
        chosen.append(int(scores.argmax()))
    top_pairs = sorted(((confusions[a, b], names[a], names[b]) for a in chosen for b in chosen if a < b), reverse=True)[
        :8
    ]

    unused = [c for c in range(n_intents) if c not in chosen]
    rng.shuffle(unused)
    n_none_train = round(0.7 * len(unused))
    none_train_intents, none_test_intents = unused[:n_none_train], unused[n_none_train:]

    agents = sorted(chosen, key=lambda c: names[c])
    labels = [names[c] for c in agents] + ["none"]
    label_of_intent = {intent: label for label, intent in enumerate(agents)}
    none_label = len(agents)

    def sample_intent(df: pd.DataFrame, intent: int, n: int) -> pd.DataFrame:
        rows = df[df.label == intent]
        return rows.sample(min(n, len(rows)), random_state=seed)

    def to_records(df: pd.DataFrame, label: int) -> list[dict]:
        return [{"text": text, "y": label} for text in df.text.tolist()]

    train_full: list[dict] = []
    train_few: list[dict] = []
    test: list[dict] = []
    for intent in agents:
        label = label_of_intent[intent]
        train_full += to_records(sample_intent(train_df, intent, cfg.max_train_per_class), label)
        train_few += to_records(sample_intent(train_df, intent, cfg.fewshot_k), label)
        test += to_records(sample_intent(test_df, intent, cfg.test_per_class), label)
    none_train = train_df[train_df.label.isin(none_train_intents)]
    train_full += to_records(none_train.sample(min(cfg.none_train, len(none_train)), random_state=seed), none_label)
    train_few += to_records(
        none_train.sample(min(cfg.fewshot_none, len(none_train)), random_state=seed + 1), none_label
    )
    none_test = test_df[test_df.label.isin(none_test_intents)]
    test += to_records(none_test.sample(min(cfg.none_test, len(none_test)), random_state=seed), none_label)
    rng.shuffle(test)  # ty: ignore[invalid-argument-type] - numpy shuffles a list in place, as in the reference runs

    descriptions = []
    for intent in agents:
        examples = " | ".join(f'"{e}"' for e in train_df[train_df.label == intent].text.sample(2, random_state=seed))
        descriptions.append(f"Handles customer requests about {_humanize(names[intent])}. Examples: {examples}")
    descriptions.append("The message does not match any listed agent (out of scope or unrelated).")
    meta = {
        "labels": labels,
        "descriptions": descriptions,
        "perm": [int(p) for p in rng.permutation(len(labels))],
        "top_confusable_pairs": [(float(n), a, b) for n, a, b in top_pairs],
        "none_train_intents": [names[c] for c in none_train_intents],
        "none_test_intents": [names[c] for c in none_test_intents],
    }
    return {"train_full": train_full, "train_few": train_few, "test": test}, meta


def _humanize(intent_name: str) -> str:
    return intent_name.replace("_", " ").replace("-", " ").strip()


def spam_record_to_json(record: dict) -> str:
    """The state a zero-shot model gets."""
    return json.dumps({"subject": record["subject"], "body": record["body"]}, ensure_ascii=False)


def spam_record_to_text(record: dict) -> str:
    """The flat text for TF-IDF and ModernBERT."""
    return "subject: " + record["subject"] + "\nbody: " + record["body"]


def _make_spam_task(train: list[dict], test: list[dict]) -> Task:
    return Task(
        name="spam", labels=["ham", "spam"], none_idx=None, question=SPAM_QUESTION, options=SPAM_OPTIONS, perm=[1, 0],
        train_states=list(map(spam_record_to_json, train)), train_text=list(map(spam_record_to_text, train)),
        train_y=np.array([r["y"] for r in train]),
        test_states=list(map(spam_record_to_json, test)), test_text=list(map(spam_record_to_text, test)),
        test_y=np.array([r["y"] for r in test]),
    )  # fmt: skip


def _make_route_task(splits: dict[str, list[dict]], meta: dict) -> Task:
    labels = meta["labels"]
    texts = {split: [r["text"] for r in records] for split, records in splits.items()}
    ys = {split: np.array([r["y"] for r in records]) for split, records in splits.items()}
    return Task(
        name="route", labels=labels, none_idx=len(labels) - 1, question=ROUTE_QUESTION,
        options=[Option(name=n, description=d) for n, d in zip(labels, meta["descriptions"], strict=True)],
        perm=meta["perm"],
        train_states=texts["train_full"], train_text=texts["train_full"], train_y=ys["train_full"],
        few_text=texts["train_few"], few_y=ys["train_few"],
        test_states=texts["test"], test_text=texts["test"], test_y=ys["test"],
        confusable_pairs=meta["top_confusable_pairs"],
    )  # fmt: skip


def compute_test_md5(task: Task) -> str:
    """Fingerprint of a test set. It depends on the exact stdlib `json` output, as in the reference runs."""
    payload = json.dumps([list(task["test_states"]), [int(v) for v in task["test_y"]]], ensure_ascii=False)
    return hashlib.md5(payload.encode("utf-8"), usedforsecurity=False).hexdigest()


def check_test_sets(tasks: dict[str, Task]) -> None:
    for name, task in tasks.items():
        found, expected = compute_test_md5(task), EXPECTED_TEST_MD5[name]
        if found == expected:
            print(f"{name:<5} test set md5 {found}   same as the reference test set")
        else:
            print(
                "!" * 100 + f"\n!! WARNING: the {name} test set fingerprint differs from the reference (md5 {found}, "
                f"expected {expected}).\n!! Other library versions can change the data. Look at the TF-IDF check in "
                "section 3: if it prints 'same' for all three accuracies, the test sets are the reference ones.\n"
                + "!"
                * 100
            )


def reference_subset_k(task: Task, k: int) -> np.ndarray:
    """Reference answer of TODO 4.1: the first k training items of every agent and the first 2k `none` items."""
    idx: list[int] = []
    for label in range(len(task["labels"])):
        rows = np.where(task["train_y"] == label)[0]
        idx += list(rows[: 2 * k if label == task["none_idx"] else k])
    return np.array(sorted(int(i) for i in idx))


def select_validation_items(route: Task, n: int, exclude: np.ndarray | None = None) -> np.ndarray:
    """The validation set of section 7, the same for every model: a fixed random order of the routing training
    items outside the reference k=32 subset (and outside `exclude`); the first n."""
    pool = np.setdiff1d(np.arange(len(route["train_y"])), reference_subset_k(route, VAL_K))
    pool = np.random.RandomState(CFG.seed).permutation(pool)
    if exclude is not None:
        pool = pool[~np.isin(pool, exclude)]
    return pool[:n]
