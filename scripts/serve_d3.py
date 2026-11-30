"""Start the vllm-metal server that holds the D3 decision model (Apple Silicon only). Used by `make serve-d3`."""

import os
import shutil
import sys

from text_classification_workshop.config import (
    D3_MAX_TOKENS,
    D3_REPO,
    D3_SERVED_NAME,
    D3_SERVER_PORT,
    MODEL_REVISIONS,
)

# The server needs no cache between requests. Its default takes most of the free memory (12 GB measured).
_KV_CACHE_BYTES = 256 * 1024 * 1024


def build_server_command() -> list[str]:
    return [
        "vllm",
        "serve",
        D3_REPO,
        "--revision",
        MODEL_REVISIONS[D3_REPO],
        "--runner",
        "pooling",
        "--served-model-name",
        D3_SERVED_NAME,
        "--max-model-len",
        str(D3_MAX_TOKENS),
        "--kv-cache-memory-bytes",
        str(_KV_CACHE_BYTES),
        "--max-num-seqs",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        str(D3_SERVER_PORT),
    ]


def main() -> None:
    if shutil.which("vllm") is None:
        sys.exit("`vllm` is not on PATH. Install vllm-metal first: https://github.com/vllm-project/vllm-metal")
    command = build_server_command()
    print(" ".join(command))
    os.execvpe(command[0], command, {**os.environ, "VLLM_METAL_BACKEND": "mlx"})


if __name__ == "__main__":
    main()
