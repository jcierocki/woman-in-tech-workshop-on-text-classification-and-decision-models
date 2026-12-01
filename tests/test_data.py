from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from text_classification_workshop.data import (
    Option,
    Task,
    build_route,
    build_spam,
    reference_subset_k,
    select_validation_items,
)
from text_classification_workshop.reference_run import TaskConfig
from text_classification_workshop.zero_shot import predict_canonical

_WORDS = ["card", "transfer", "top", "up", "pending", "declined", "fee", "cash", "pin", "rate", "account", "refund"]


def _build_intent_frame(n_intents: int, per_intent: int, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    rows = [
        {"text": f"intent{label} {' '.join(rng.choice(_WORDS, size=4))} {i}", "label": label}
        for label in range(n_intents)
        for i in range(per_intent)
    ]
    return pd.DataFrame(rows)


def _build_spam_frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    y = rng.randint(2, size=n)
    return pd.DataFrame(
        {
            "subject": [f"{'free offer' if v else 'meeting'} {i}" for i, v in enumerate(y)],
            "body": [
                f"{'click here to win' if v else 'notes from the call'} {i} {rng.randint(1000)}"
                for i, v in enumerate(y)
            ],
            "y": y,
        }
    )


def test_build_route_keeps_the_agents_and_none_apart() -> None:
    cfg = TaskConfig(
        n_classes=5, max_train_per_class=10, fewshot_k=3, fewshot_none=4, test_per_class=4, none_train=12, none_test=6
    )
    train, test = _build_intent_frame(12, 20, seed=0), _build_intent_frame(12, 8, seed=1)

    splits, meta = build_route(train, test, [f"intent_{i}" for i in range(12)], cfg)

    assert meta["labels"][-1] == "none"
    assert len(meta["labels"]) == 6
    assert sorted(meta["perm"]) == list(range(6))
    assert set(meta["none_train_intents"]).isdisjoint(meta["none_test_intents"])
    assert len(splits["test"]) == 5 * 4 + 6
    assert sum(r["y"] == 5 for r in splits["train_few"]) == 4


def test_build_spam_gives_the_configured_sizes_and_spam_ratios() -> None:
    cfg = TaskConfig(spam_train=40, spam_test=20, spam_test_spam_ratio=0.25)

    train, test = build_spam(_build_spam_frame(400, seed=0), _build_spam_frame(200, seed=1), cfg)

    assert (len(train), sum(r["y"] for r in train)) == (40, 20)
    assert (len(test), sum(r["y"] for r in test)) == (20, 5)


def test_reference_subsets_are_nested_and_contain_twice_k_none_items(route_task: Task) -> None:
    subset_8, subset_16 = reference_subset_k(route_task, 8), reference_subset_k(route_task, 16)

    assert set(subset_8) <= set(subset_16)
    assert int((route_task["train_y"][subset_8] == route_task["none_idx"]).sum()) == 16


def test_validation_items_are_outside_the_k32_subset_and_the_excluded_items(route_task: Task) -> None:
    excluded = np.arange(100)

    val_idx = select_validation_items(route_task, 50, exclude=excluded)

    assert len(val_idx) == 50
    assert set(val_idx).isdisjoint(reference_subset_k(route_task, 32))
    assert set(val_idx).isdisjoint(excluded)


def test_predict_canonical_maps_probabilities_back_to_the_label_order() -> None:
    options = [Option(name=n, description=n) for n in ("a", "b", "c")]

    def prefer_the_last_option_shown(states: Sequence[str], shown: list[Option], _question: str) -> np.ndarray:
        assert [o["name"] for o in shown] == ["c", "a", "b"]
        return np.tile([0.1, 0.2, 0.7], (len(states), 1))

    probs = predict_canonical(prefer_the_last_option_shown, ["x", "y"], options, "q", perm=[2, 0, 1])

    assert probs[0] == pytest.approx([0.2, 0.7, 0.1])  # "b" was shown last, so it gets 0.7
