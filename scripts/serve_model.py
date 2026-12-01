"""Start the vllm-metal server with Qwen3.5-4B for the notebook (Apple Silicon only): `make serve-qwen`."""

import argparse
import os
import shutil
import sys

from text_classification_workshop.config import (
    MODEL_SERVER_PORT,
    QWEN_MLX_BUILDS,
    QWEN_MLX_DEFAULT_BUILD,
    QWEN_SERVED_NAME,
    QWEN_SERVER_MAX_TOKENS,
    QWEN_SERVER_TOP_LOGPROBS,
)
from text_classification_workshop.reference_run import MODEL_REVISIONS

_MIB = 1024 * 1024
# The default cache takes most of the free memory (12 GB measured). Qwen keeps the shared start of the prompts
# (question + options) in the cache: 6 times faster on routing.
_QWEN_KV_CACHE_BYTES = 512 * _MIB


def build_server_command(qwen_build: str = QWEN_MLX_DEFAULT_BUILD) -> list[str]:
    repo = QWEN_MLX_BUILDS[qwen_build]
    return [
        "vllm",
        "serve",
        repo,
        "--revision",
        MODEL_REVISIONS[repo],
        "--served-model-name",
        QWEN_SERVED_NAME,
        "--max-model-len",
        str(QWEN_SERVER_MAX_TOKENS),
        "--kv-cache-memory-bytes",
        str(_QWEN_KV_CACHE_BYTES),
        "--max-num-seqs",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        str(MODEL_SERVER_PORT),
        # The API returns at most 20 token log-probabilities by default, and routing has 21 option letters.
        "--max-logprobs",
        str(QWEN_SERVER_TOP_LOGPROBS),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-build", choices=list(QWEN_MLX_BUILDS), default=QWEN_MLX_DEFAULT_BUILD)
    arguments = parser.parse_args()
    if shutil.which("vllm") is None:
        sys.exit("`vllm` is not on PATH. Install vllm-metal first: https://github.com/vllm-project/vllm-metal")
    command = build_server_command(arguments.qwen_build)
    print(" ".join(command))
    os.execvpe(command[0], command, {**os.environ, "VLLM_METAL_BACKEND": "mlx"})


if __name__ == "__main__":
    main()
