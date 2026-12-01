"""Start the vllm-metal server for one model of the notebook (Apple Silicon only): `make serve-d3`, `make serve-qwen`.

Both models use the same port, so only one server runs at a time and their memory never adds up.
"""

import argparse
import os
import shutil
import sys

from text_classification_workshop.config import (
    D3_MAX_TOKENS,
    D3_REPO,
    D3_SERVED_NAME,
    MODEL_SERVER_PORT,
    QWEN_MLX_BUILDS,
    QWEN_MLX_DEFAULT_BUILD,
    QWEN_SERVED_NAME,
    QWEN_SERVER_MAX_TOKENS,
    QWEN_SERVER_TOP_LOGPROBS,
)
from text_classification_workshop.reference_run import MODEL_REVISIONS

_MIB = 1024 * 1024
# The default cache takes most of the free memory (12 GB measured). D3 needs no cache between requests.
_D3_KV_CACHE_BYTES = 256 * _MIB
# Qwen keeps the shared start of the prompts (question + options) in the cache: 6 times faster on routing.
_QWEN_KV_CACHE_BYTES = 512 * _MIB


def build_server_command(model: str, qwen_build: str = QWEN_MLX_DEFAULT_BUILD) -> list[str]:
    if model == "d3":
        repo, served_name, max_tokens, kv_cache_bytes = D3_REPO, D3_SERVED_NAME, D3_MAX_TOKENS, _D3_KV_CACHE_BYTES
        model_options = ["--runner", "pooling"]
    else:
        repo, served_name = QWEN_MLX_BUILDS[qwen_build], QWEN_SERVED_NAME
        max_tokens, kv_cache_bytes = QWEN_SERVER_MAX_TOKENS, _QWEN_KV_CACHE_BYTES
        # The API returns at most 20 token log-probabilities by default, and routing has 21 option letters.
        model_options = ["--max-logprobs", str(QWEN_SERVER_TOP_LOGPROBS)]
    return [
        "vllm",
        "serve",
        repo,
        "--revision",
        MODEL_REVISIONS[repo],
        "--served-model-name",
        served_name,
        "--max-model-len",
        str(max_tokens),
        "--kv-cache-memory-bytes",
        str(kv_cache_bytes),
        "--max-num-seqs",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        str(MODEL_SERVER_PORT),
        *model_options,
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["d3", "qwen"])
    parser.add_argument("--qwen-build", choices=list(QWEN_MLX_BUILDS), default=QWEN_MLX_DEFAULT_BUILD)
    arguments = parser.parse_args()
    if shutil.which("vllm") is None:
        sys.exit("`vllm` is not on PATH. Install vllm-metal first: https://github.com/vllm-project/vllm-metal")
    command = build_server_command(arguments.model, arguments.qwen_build)
    print(" ".join(command))
    os.execvpe(command[0], command, {**os.environ, "VLLM_METAL_BACKEND": "mlx"})


if __name__ == "__main__":
    main()
