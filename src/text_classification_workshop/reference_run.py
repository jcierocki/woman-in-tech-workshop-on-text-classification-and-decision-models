"""The definition of the measured reference runs: datasets, pinned revisions, the tasks and the label curve.

Do not tune these values. A change needs a new measured run (see `docs/tutor_guide.md`).
"""

from dataclasses import dataclass

import numpy as np

from text_classification_workshop.config import (
    D3_REPO,
    ENCODER_REPO,
    LAYA_REPO,
    QWEN_2B_REPO,
    QWEN_4B_REPO,
    QWEN_MLX_BUILDS,
)

SPAM_DATASET = "SetFit/enron_spam"
BANKING77_DATASET = "PolyAI/banking77"

# Commit SHAs of the Hugging Face repositories. D3 runs remote code (`trust_remote_code=True`), so it must be pinned.
MODEL_REVISIONS = {
    D3_REPO: "6c01fba14e74f63b70e1ef442b0b6d1b934339d5",
    QWEN_MLX_BUILDS["mxfp8"]: "a34dd69c7f165c0db75d71061e1bd8f4aeb9eead",
    QWEN_MLX_BUILDS["mxfp4"]: "8e9cb97ec8ee0f6a04021220b7a6b5845353df56",
    ENCODER_REPO: "8949b909ec900327062f0ebf497f51aef5e6f0c8",
    QWEN_4B_REPO: "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    QWEN_2B_REPO: "15852e8c16360a2fea060d615a32b45270f8a8fc",
    LAYA_REPO: "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851",  # `laya.PINNED_REVISIONS`, reviewed by the publisher
}
DATASET_REVISIONS = {
    SPAM_DATASET: "1916f66c89d52221ae33eb57d44498b4f3a5df22",
    BANKING77_DATASET: "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
}

# The measured reference run: Colab, free T4, datasets 4.8.5.
EXPECTED_ENV = {"python": "3.13", "torch": "2.14", "transformers": "5.22"}
EXPECTED_TEST_MD5 = {"spam": "6a9691e483e4841f22659a2eb030b0a5", "route": "97872c08a65f54d06311d4a08690392f"}


@dataclass(slots=True, frozen=True)
class TaskConfig:
    """Task definition. Do not change it: the test sets must stay the same as in the reference runs."""

    seed: int = 0
    spam_train: int = 1000
    spam_train_spam_ratio: float = 0.5
    spam_test: int = 400
    spam_test_spam_ratio: float = 0.10
    spam_hard_frac: float = 0.5
    spam_max_body_chars: int = 1500
    spam_max_len: int = 512
    n_classes: int = 20
    max_train_per_class: int = 150
    fewshot_k: int = 8
    fewshot_none: int = 16
    test_per_class: int = 20
    none_train: int = 300
    none_test: int = 100
    epochs_spam: int = 3


CFG = TaskConfig()

CURVE_K = (8, 16, 32, 64, 150)  # labelled examples per agent on the label curve (k=150 = the full training set)
VAL_K = 32  # the validation items of section 7 come from outside the k=32 subset (and so outside k=8 and k=16)
# k -> (epochs, batch size), fixed before looking at any test result. k=8 and k=150 = reference runs.
EPOCHS_FOR_K = {8: (15, 16), 16: (12, 16), 32: (10, 16), 64: (8, 32), 150: (6, 32)}

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

COSTS = {"correct": 0.0, "handoff": 1.0, "wrong": 5.0}  # section 7: the cost of one routing decision
THRESHOLD_GRID = np.round(np.arange(0.0, 1.0, 0.02), 2)
