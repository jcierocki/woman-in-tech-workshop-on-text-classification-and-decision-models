"""Workshop configuration: the ONLY place with values for the organisers to tune.

Participants do not change anything here. Tune `LIMITS` and `LLM_NAME` after a dry run on a free Colab T4.
"""

from dataclasses import dataclass

import numpy as np

# ---- models
LLM_NAME = "Qwen/Qwen3.5-4B"  # measured on a free T4: 8.5 GB allocated / 13.3 GB reserved, ~0.8 s per routing item
LLM_FALLBACK = "Qwen/Qwen3.5-2B"  # tried automatically if LLM_NAME fails to load (not prefetched: 4.55 GB more)
KAI_REPO = "vllm-sr/Decision-2.0-Kai-0.6B"
ENCODER_REPO = "answerdotai/ModernBERT-base"

# Commit SHAs of the Hugging Face model repositories. Kai loads REMOTE CODE (`trust_remote_code=True`), so it must be
# pinned. `None` means "latest", which is not reproducible.
MODEL_REVISIONS: dict[str, str | None] = {
    KAI_REPO: "cc7f30cda9e7c7b28c5f71ef33f01e09385f1c4b",
    ENCODER_REPO: "8949b909ec900327062f0ebf497f51aef5e6f0c8",
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
}

# ---- environment of the measured reference run (Colab, free T4)
PIP_PINS = {"datasets": "datasets==4.8.5"}  # the test-set md5 below was computed with this version
EXPECTED_ENV = {"python": "3.13", "torch": "2.14", "transformers": "5.22"}  # measured: 3.13.16 / 2.14.1+cu130 / 5.22.1
EXPECTED_TEST_MD5 = {"spam": "6a9691e483e4841f22659a2eb030b0a5", "route": "97872c08a65f54d06311d4a08690392f"}

# ---- time knobs per run mode: number of TEST items, probe items and validation items. LLM_N=None = full test sets.
#      "full" = default on a T4 (~34 min of compute for the core); "subset" = slow or small GPU;
#      "results" = no model runs, static reference table.


@dataclass(slots=True, frozen=True)
class RunLimits:
    """How much of each experiment runs in one run mode."""

    kai_spam_n: int
    kai_route_n: int
    kai_probe_n: int
    val_n: int
    mbert_k: tuple[int, ...]
    llm_n: int | None
    llm_probe_n: int
    llm_budget_s: int
    llm: str | None


LIMITS: dict[str, RunLimits] = {
    "full": RunLimits(
        kai_spam_n=400, kai_route_n=500, kai_probe_n=100, val_n=300, mbert_k=(8, 16, 32, 64, 150),
        llm_n=None, llm_probe_n=100, llm_budget_s=600, llm=None,
    ),
    "subset": RunLimits(
        kai_spam_n=100, kai_route_n=100, kai_probe_n=30, val_n=100, mbert_k=(8, 32),
        llm_n=30, llm_probe_n=20, llm_budget_s=60, llm="Qwen/Qwen3.5-2B",
    ),
    "results": RunLimits(
        kai_spam_n=0, kai_route_n=0, kai_probe_n=0, val_n=300, mbert_k=(),
        llm_n=0, llm_probe_n=0, llm_budget_s=0, llm=None,
    ),
}  # fmt: skip


@dataclass(slots=True, frozen=True)
class TaskConfig:
    """Task definition. Do not change: the test sets must stay the same as in the reference runs."""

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
VAL_K = 32  # section 7 validation items come from outside the k=32 subset (and so outside k=8, 16)
# k -> (epochs, batch size), fixed BEFORE looking at any test result.
# k=8 and k=150 = reference runs; k=16/32/64 = our guess.
EPOCHS_FOR_K = {8: (15, 16), 16: (12, 16), 32: (10, 16), 64: (8, 32), 150: (6, 32)}

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# ---- section 7: cost of a routing decision, and the threshold grid
COSTS = {"correct": 0.0, "handoff": 1.0, "wrong": 5.0}
GRID = np.round(np.arange(0.0, 1.0, 0.02), 2)
