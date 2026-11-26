from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from text_classification_workshop.config import TaskConfig
from text_classification_workshop.data import build_route, build_spam
from text_classification_workshop.session import Option
from text_classification_workshop.tasks import predict_canonical

_WORDS = ["card", "transfer", "top", "up", "pending", "declined", "fee", "cash", "pin", "rate", "account", "refund"]


def _build_intent_frame(n_intents: int, per_intent: int, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    rows = []
    for label in range(n_intents):
        for i in range(per_intent):
            words = rng.choice(_WORDS, size=4)
            rows.append({"text": f"intent{label} {' '.join(words)} {i}", "label": label})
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
    trn, tst = _build_intent_frame(12, 20, seed=0), _build_intent_frame(12, 8, seed=1)

    route, meta = build_route(trn, tst, [f"intent_{i}" for i in range(12)], cfg)

    assert len(meta["labels"]) == 6
    assert meta["labels"][-1] == "none"
    assert sorted(meta["perm"]) == list(range(6))
    assert set(meta["oos_train_intents"]).isdisjoint(meta["oos_test_intents"])
    assert len(route["test"]) == 5 * 4 + 6
    assert sum(r["y"] == 5 for r in route["train_few"]) == 4


def test_build_route_is_reproducible() -> None:
    cfg = TaskConfig(
        n_classes=4, max_train_per_class=5, fewshot_k=2, fewshot_none=2, test_per_class=2, none_train=4, none_test=2
    )
    trn, tst = _build_intent_frame(10, 12, seed=0), _build_intent_frame(10, 6, seed=1)
    names = [f"intent_{i}" for i in range(10)]

    assert build_route(trn, tst, names, cfg) == build_route(trn, tst, names, cfg)


def test_build_spam_gives_the_configured_sizes_and_spam_ratios() -> None:
    cfg = TaskConfig(spam_train=40, spam_test=20, spam_test_spam_ratio=0.25)
    tr, te = _build_spam_frame(400, seed=0), _build_spam_frame(200, seed=1)

    train, test = build_spam(tr, te, cfg)

    assert len(train) == 40
    assert sum(r["y"] for r in train) == 20
    assert len(test) == 20
    assert sum(r["y"] for r in test) == 5


def test_predict_canonical_maps_probabilities_back_to_the_label_order() -> None:
    options = [Option(name=n, description=n) for n in ("a", "b", "c")]

    def prefer_the_last_option_shown(states: Sequence[str], shown: list[Option], question: str) -> np.ndarray:  # noqa: ARG001
        return np.tile([0.1, 0.2, 0.7], (len(states), 1))

    probs = predict_canonical(prefer_the_last_option_shown, ["x", "y"], options, "q", perm=[2, 0, 1])

    assert probs[0] == pytest.approx([0.2, 0.7, 0.1])  # options "c", "a", "b" were shown: "b" got 0.7
