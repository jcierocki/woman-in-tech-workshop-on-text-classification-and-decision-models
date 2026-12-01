"""Workshop configuration: the values that the organisers can tune (models, servers, API, run limits).

The values that must stay the same as in the measured reference runs are in `reference_run.py`.
"""

from dataclasses import dataclass

QWEN_4B_REPO = "Qwen/Qwen3.5-4B"
QWEN_2B_REPO = "Qwen/Qwen3.5-2B"
LLM_NAME = QWEN_4B_REPO  # measured on a free T4: 8.5 GB allocated / 13.3 GB reserved, ~0.8 s per routing item
LLM_FALLBACK = QWEN_2B_REPO  # tried if LLM_NAME fails to load (not prefetched: 4.55 GB more)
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
# Names of the environment variables that a user sets. The first one overrides `RUN_MODE` of the notebook.
RUN_MODE_ENV_VAR = "WORKSHOP_RUN_MODE"
# Hosted models of the Gemini API (every platform, they need an API key). LiteLLM reads the key from this variable.
GEMINI_API_KEY_NAME = "GEMINI_API_KEY"
GEMINI_DECISION_MODEL = {"model": "gemini/gemini-decision-1"}  # a decision model: probabilities for the options
# A chat LLM: it returns no log-probabilities. Minimal reasoning: a one-letter answer needs no thinking tokens.
GEMINI_CHAT_MODEL = {"model": "gemini/gemini-3.5-flash-lite", "reasoning_effort": "minimal"}
D3_MAX_TOKENS = 2048  # the limit of vllm-metal for one D3 request; our longest request has 1,194 tokens
ENCODER_REPO = "answerdotai/ModernBERT-base"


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
        llm_n=30, llm_probe_n=20, llm_budget_s=60, llm=QWEN_2B_REPO, api_n=50,
    ),
    "results": RunLimits(
        kai_spam_n=0, kai_route_n=0, kai_probe_n=0, val_n=300, modernbert_k=(),
        llm_n=0, llm_probe_n=0, llm_budget_s=0, llm=None, api_n=0,
    ),
}  # fmt: skip
