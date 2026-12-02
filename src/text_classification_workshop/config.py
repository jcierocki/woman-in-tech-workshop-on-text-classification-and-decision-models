"""Workshop configuration: the values that the organisers can tune (models, servers, API, run limits).

The values that must stay the same as in the measured reference runs are in `reference_run.py`.
"""

from dataclasses import dataclass
from pathlib import Path

QWEN_4B_REPO = "Qwen/Qwen3.5-4B"
QWEN_2B_REPO = "Qwen/Qwen3.5-2B"
LLM_NAME = QWEN_4B_REPO  # measured on a free T4: 8.5 GB allocated / 13.3 GB reserved, ~0.8 s per routing item
LLM_FALLBACK = QWEN_2B_REPO  # tried if LLM_NAME fails to load (not prefetched: 4.55 GB more)
# Decision 3.0 lite (0.85B, BF16, remote code, base model Qwen3.5-0.8B). It runs inside the notebook kernel with
# transformers, on CUDA or MPS. The 2.2B `vllm-sr/d3-nano` has the same code and API, but its section 5 took about
# 22 minutes on a T4.
D3_REPO = "vllm-sr/d3-lite"
# Apple Silicon: MLX builds of Qwen3.5-4B, already quantized. `make serve-qwen` serves one with vllm-metal.
# Measured on an M5 Pro: mxfp8 = routing accuracy 0.758 at 5.7 GB of weights and activations (the T4 run: 0.752),
# mxfp4 = 0.700 at 3.7 GB, for a Mac with 18 GB of memory or less.
QWEN_MLX_BUILDS = {"mxfp8": "mlx-community/Qwen3.5-4B-mxfp8", "mxfp4": "mlx-community/Qwen3.5-4B-mxfp4"}
QWEN_MLX_DEFAULT_BUILD = "mxfp8"
QWEN_SERVED_NAME = "qwen"
QWEN_SERVER_MAX_TOKENS = 4096
QWEN_SERVER_TOP_LOGPROBS = 32  # routing has 21 option letters; the API default is at most 20 tokens
# The port of the local Qwen3.5 server.
MODEL_SERVER_PORT = 8011
MODEL_SERVER_URL = f"http://127.0.0.1:{MODEL_SERVER_PORT}"
# LiteLLM arguments of the Qwen3.5 model on the local server. LiteLLM needs an API key argument; the server ignores it.
QWEN_LOCAL_MODEL = {"model": f"hosted_vllm/{QWEN_SERVED_NAME}", "api_base": f"{MODEL_SERVER_URL}/v1", "api_key": "none"}
# Names of the environment variables that a user sets. The first one overrides `RUN_MODE` of the notebook.
RUN_MODE_ENV_VAR = "WORKSHOP_RUN_MODE"
# Hosted models of the Gemini API (every platform, they need an API key). LiteLLM reads the key from this variable.
GEMINI_API_KEY_NAME = "GEMINI_API_KEY"
GEMINI_DECISION_MODEL = {"model": "gemini/gemini-decision-1"}  # a decision model: probabilities for the options
# A chat LLM: it returns no log-probabilities. Minimal reasoning: a one-letter answer needs no thinking tokens.
GEMINI_CHAT_MODEL = {"model": "gemini/gemini-3.5-flash-lite", "reasoning_effort": "minimal"}
# The time limit of one model request (hosted API or local server). The LiteLLM default is 6000 s, so a hung request
# blocks a cell for 100 minutes. 60 s leaves room for the slow first request to a local server.
API_REQUEST_TIMEOUT_S = 60.0
ENCODER_REPO = "answerdotai/ModernBERT-base"
# Laya: a zero-shot decision model (ModernBERT-large + decision head, 421M, FP16 weights). The checkpoint was trained
# with all options in `head_max_len` tokens. A wider budget made routing worse (docs/apple_silicon_port_findings.md).
LAYA_REPO = "convaiinnovations/laya"
LAYA_MAX_LEN = 512
LAYA_HEAD_MAX_LEN = 192
# Apple Silicon: Core ML on the GPU. Measured on an M5 Pro: 18 ms per item, same accuracy as the package on MPS.
# "CPU_AND_NE" (Neural Engine) gives the same answers but takes 58 ms per item.
LAYA_COREML_COMPUTE_UNITS = "CPU_AND_GPU"
LAYA_COREML_CACHE_DIR = Path.home() / ".cache" / "text-classification-workshop" / "laya-coreml"


@dataclass(slots=True, frozen=True)
class RunLimits:
    """How much of each experiment runs in one run mode. `llm_n=None` means the full test sets."""

    d3_spam_n: int
    d3_route_n: int
    d3_probe_n: int
    val_n: int
    modernbert_k: tuple[int, ...]
    llm_n: int | None
    llm_probe_n: int
    llm_budget_s: int
    llm: str | None
    api_n: int | None  # test items per task for the hosted API models; None = the full test sets


# "full": default on a T4. "subset": slow or small GPU. "results": no model runs, the scoreboard shows the reference
# results. The local D3 lite and Qwen3.5 steps run only when the notebook flags RUN_LOCAL_D3 / RUN_LOCAL_QWEN are True.
# "full" trains ModernBERT at 3 points of the label curve (~3.7 min on a T4), not at all of CURVE_K (~6 min).
# `api_n` is below the full test sets because a workshop shares one API key and its rate limit (Gemini Decision 1,
# tier 1: 1,000,000 tokens per minute; one full run of both test sets sends about 800,000 tokens). With 100 items per
# task, one participant sends 200 requests per Gemini model. Lower it for a large room.
LIMITS = {
    "full": RunLimits(
        d3_spam_n=400, d3_route_n=500, d3_probe_n=100, val_n=300, modernbert_k=(8, 32, 150),
        llm_n=None, llm_probe_n=100, llm_budget_s=600, llm=None, api_n=100,
    ),
    "subset": RunLimits(
        d3_spam_n=100, d3_route_n=100, d3_probe_n=30, val_n=100, modernbert_k=(8, 32),
        llm_n=30, llm_probe_n=20, llm_budget_s=60, llm=QWEN_2B_REPO, api_n=50,
    ),
    "results": RunLimits(
        d3_spam_n=0, d3_route_n=0, d3_probe_n=0, val_n=300, modernbert_k=(),
        llm_n=0, llm_probe_n=0, llm_budget_s=0, llm=None, api_n=0,
    ),
}  # fmt: skip
