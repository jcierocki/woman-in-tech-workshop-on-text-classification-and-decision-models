"""Workshop configuration: the only place with values for the organisers to tune."""

from dataclasses import dataclass

import numpy as np

LLM_NAME = "Qwen/Qwen3.5-4B"  # measured on a free T4: 8.5 GB allocated / 13.3 GB reserved, ~0.8 s per routing item
LLM_FALLBACK = "Qwen/Qwen3.5-2B"  # tried if LLM_NAME fails to load (not prefetched: 4.55 GB more)
KAI_REPO = "vllm-sr/Decision-2.0-Kai-0.6B"
# Decision 3.0 nano (2.2B), an MLX 8-bit build of vllm-sr/d3-nano: 3.9 GB in the server instead of 5.3 GB (BF16),
# with the same accuracy on both test sets (measured on an M5 Pro). It runs in a vllm-metal server: `make serve-d3`.
D3_REPO = "Jundot/d3-nano-oQ8e"
D3_SERVED_NAME = "d3"
# Apple Silicon: MLX builds of Qwen3.5-4B, already quantized. `make serve-qwen` serves one with vllm-metal.
# Measured on an M5 Pro: mxfp8 = routing accuracy 0.758 at 5.7 GB of weights and activations (the T4 run: 0.752),
# mxfp4 = 0.700 at 3.7 GB, for a Mac with 18 GB of memory or less.
QWEN_MLX_BUILDS = {"mxfp8": "mlx-community/Qwen3.5-4B-mxfp8", "mxfp4": "mlx-community/Qwen3.5-4B-mxfp4"}
QWEN_MLX_DEFAULT_BUILD = "mxfp8"
QWEN_SERVED_NAME = "qwen"
QWEN_SERVER_MAX_TOKENS = 4096
QWEN_SERVER_TOP_LOGPROBS = 32  # routing has 21 option letters; the API default is at most 20 tokens
# One port for both model servers: only one of them can run at a time, so their memory never adds up.
MODEL_SERVER_PORT = 8011
MODEL_SERVER_URL = f"http://127.0.0.1:{MODEL_SERVER_PORT}"
# LiteLLM arguments of the models on the local server. LiteLLM needs an API key argument; the server ignores it.
D3_LOCAL_MODEL = {"model": f"hosted_vllm/{D3_SERVED_NAME}", "api_base": f"{MODEL_SERVER_URL}/v1", "api_key": "none"}
QWEN_LOCAL_MODEL = {"model": f"hosted_vllm/{QWEN_SERVED_NAME}", "api_base": f"{MODEL_SERVER_URL}/v1", "api_key": "none"}
# Hosted models of the Gemini API (every platform, they need an API key). LiteLLM reads the key from this variable.
GEMINI_API_KEY_NAME = "GEMINI_API_KEY"
GEMINI_DECISION_MODEL = {"model": "gemini/gemini-decision-1"}  # a decision model: probabilities for the options
# A chat LLM: it returns no log-probabilities. Minimal reasoning: a one-letter answer needs no thinking tokens.
GEMINI_CHAT_MODEL = {"model": "gemini/gemini-3.5-flash-lite", "reasoning_effort": "minimal"}
D3_MAX_TOKENS = 2048  # the limit of vllm-metal for one D3 request; our longest request has 1,194 tokens
ENCODER_REPO = "answerdotai/ModernBERT-base"
SPAM_DATASET = "SetFit/enron_spam"
BANKING77_DATASET = "PolyAI/banking77"

# Commit SHAs of the Hugging Face repositories. Kai runs remote code (`trust_remote_code=True`), so it must be pinned.
MODEL_REVISIONS = {
    KAI_REPO: "cc7f30cda9e7c7b28c5f71ef33f01e09385f1c4b",
    D3_REPO: "955a0bd8fd56381a7418bd220afd6dac5c0845d3",
    QWEN_MLX_BUILDS["mxfp8"]: "a34dd69c7f165c0db75d71061e1bd8f4aeb9eead",
    QWEN_MLX_BUILDS["mxfp4"]: "8e9cb97ec8ee0f6a04021220b7a6b5845353df56",
    ENCODER_REPO: "8949b909ec900327062f0ebf497f51aef5e6f0c8",
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
}
DATASET_REVISIONS = {
    SPAM_DATASET: "1916f66c89d52221ae33eb57d44498b4f3a5df22",
    BANKING77_DATASET: "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
}

# The measured reference run: Colab, free T4, datasets 4.8.5.
EXPECTED_ENV = {"python": "3.13", "torch": "2.14", "transformers": "5.22"}
EXPECTED_TEST_MD5 = {"spam": "6a9691e483e4841f22659a2eb030b0a5", "route": "97872c08a65f54d06311d4a08690392f"}


@dataclass(slots=True, frozen=True)
class RunLimits:
    """How much of each experiment runs in one run mode. `llm_n=None` means the full test sets."""

    kai_spam_n: int
    kai_route_n: int
    kai_probe_n: int
    val_n: int
    modernbert_k: tuple[int, ...]
    llm_n: int | None
    llm_probe_n: int
    llm_budget_s: int
    llm: str | None
    api_n: int | None  # test items per task for the hosted API models; None = the full test sets


# "full": default on a T4 (~34 min of compute for the core). "subset": slow or small GPU.
# "results": no model runs, the scoreboard shows the reference results.
# `api_n` is below the full test sets because a workshop shares one API key and its rate limit (Gemini Decision 1,
# tier 1: 1,000,000 tokens per minute; one full run of both test sets sends about 800,000 tokens).
LIMITS = {
    "full": RunLimits(
        kai_spam_n=400, kai_route_n=500, kai_probe_n=100, val_n=300, modernbert_k=(8, 16, 32, 64, 150),
        llm_n=None, llm_probe_n=100, llm_budget_s=600, llm=None, api_n=200,
    ),
    "subset": RunLimits(
        kai_spam_n=100, kai_route_n=100, kai_probe_n=30, val_n=100, modernbert_k=(8, 32),
        llm_n=30, llm_probe_n=20, llm_budget_s=60, llm="Qwen/Qwen3.5-2B", api_n=50,
    ),
    "results": RunLimits(
        kai_spam_n=0, kai_route_n=0, kai_probe_n=0, val_n=300, modernbert_k=(),
        llm_n=0, llm_probe_n=0, llm_budget_s=0, llm=None, api_n=0,
    ),
}  # fmt: skip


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
