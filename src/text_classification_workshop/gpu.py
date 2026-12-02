"""Run modes, the GPU device (CUDA or Apple Silicon MPS), GPU memory, latency and the environment report.

torch is optional: without a GPU nothing runs live.
"""

import ctypes
import gc
import importlib
import importlib.util
import json
import logging
import os
import platform
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from enum import StrEnum, auto
from typing import Any

import numpy as np
from huggingface_hub import snapshot_download

from text_classification_workshop.config import (
    ENCODER_REPO,
    LIMITS,
    MODEL_SERVER_URL,
    QWEN_MLX_BUILDS,
    QWEN_SERVED_NAME,
    RUN_MODE_ENV_VAR,
)
from text_classification_workshop.model_server import resolve_server_run_mode
from text_classification_workshop.reference_run import EXPECTED_ENV, MODEL_REVISIONS

# torch reads it at import time: an operator that MPS does not have then runs on the CPU instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

try:
    import torch
except ImportError:  # local CPU-only setup without the `gpu` extra
    torch = None


class DeviceType(StrEnum):
    CUDA = auto()
    MPS = auto()
    OTHER = auto()


def _detect_device() -> DeviceType | None:
    if torch is None:
        return None
    if torch.cuda.is_available():
        return DeviceType.CUDA
    if torch.backends.mps.is_available():
        return DeviceType.MPS

    return DeviceType.OTHER


DEVICE = _detect_device()
_CUDA = torch.cuda if torch is not None and DEVICE == DeviceType.CUDA else None
_MPS = torch.mps if torch is not None and DEVICE == DeviceType.MPS else None
# A T4 trains in fp16 autocast. On MPS, fp32 is faster and needs less memory than fp16 or bf16 autocast (measured).
USE_MIXED_PRECISION = DEVICE == DeviceType.CUDA
# The MPS allocator keeps a buffer for every batch shape, so long inputs with many lengths fill the memory. For them,
# three settings bound it (measured on spam, max_len 512, batch 16: 16 GB -> 5.4 GB at about the same speed):
# micro-batches with gradient accumulation, padding to length buckets, and clearing the cache after a micro-batch.
# Short inputs (routing, max_len 64) need none of them, and micro-batches make them 3 times slower.
_MPS_LONG_INPUT_TOKENS = 128
_MPS_MICRO_BATCH_SIZE = 2


def resolve_run_mode(requested: str) -> str:
    """Return the requested run mode (or the one in WORKSHOP_RUN_MODE), or "results" when there is no GPU."""
    requested = os.environ.get(RUN_MODE_ENV_VAR, requested)
    if requested not in LIMITS:
        raise ValueError(f"RUN_MODE must be one of {list(LIMITS)}")
    if requested != "results" and DEVICE is None:
        print(
            "="
            * 100
            + "\n== NO GPU FOUND -> RUN_MODE = 'results'. Models are NOT run: their cells print a note, and the\n"
            "== scoreboard uses our reference results (T4, full test sets). TF-IDF still runs live on the CPU.\n"
            "== To run the models on Colab: Runtime -> Change runtime type -> T4 GPU, then run all again.\n"
            "== To run them on an Apple Silicon Mac: `make dev-gpu` (see README.md).\n" + "=" * 100
        )
        return "results"
    return requested


def resolve_llm_run_mode(run_mode: str, mac_llm: str) -> str:
    """The run mode of the chat LLM steps. CUDA: the model runs in the kernel. Apple Silicon: `mac_llm` is "server"
    (vllm-metal, `make serve-qwen`) or the name of an MLX build that runs in the kernel with mlx-lm."""
    if mac_llm != "server" and mac_llm not in QWEN_MLX_BUILDS:
        raise ValueError(f"MAC_LLM must be 'server' or one of {list(QWEN_MLX_BUILDS)}")
    if run_mode == "results" or DEVICE == "cuda":
        return run_mode
    if mac_llm == "server":
        hint = "On an Apple Silicon Mac, stop the other model server and run `make serve-qwen` first."
        return resolve_server_run_mode(run_mode, MODEL_SERVER_URL, QWEN_SERVED_NAME, hint)
    if importlib.util.find_spec("mlx_lm") is None:
        print("mlx-lm is not installed: the Qwen3.5 steps are skipped. Run `make dev-mlx` first.")
        return "results"
    return run_mode


def run_gpu_step[**P, T](run_mode: str, name: str, step: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T | None:
    """Run `step(*args, **kwargs)` if the run mode allows it. On a skip or a failure, return None: the reference rows
    stand in."""
    if run_mode == "results":
        print(f"[results mode] {name}: not run - see the reference rows")
        return None
    start = time.time()
    try:
        result = step(*args, **kwargs)
    except Exception as e:  # one failing model must not stop "Run all"
        traceback.print_exc(limit=2)
        print(f"[failed] {name} ({type(e).__name__}: {str(e)[:160]}) - the notebook continues with the reference rows")
        free_gpu_memory()
        return None
    print(f"[live] {name} done in {time.time() - start:.0f} s")
    return result


def resolve_optional_run_mode(run_mode: str, enabled: bool, flag_name: str) -> str:
    """The run mode of an optional local model: "results" (its reference rows stand in) unless its flag is True."""
    if run_mode != "results" and not enabled:
        print(f"{flag_name} = False: this local model does not run, its reference rows stand in.")
        return "results"
    return run_mode


def prefetch_models_in_background(run_mode: str, optional_repos: Sequence[str | None] = ()) -> None:
    """Download the model weights while the participants work (ModernBERT ~26 s, Qwen3.5-4B ~110 s on Colab).
    `optional_repos`: the optional local models that will run (None = skipped)."""
    if run_mode == "results":
        return

    def download_all() -> None:
        try:
            for repo in filter(None, (ENCODER_REPO, *optional_repos)):
                start = time.time()
                snapshot_download(repo, revision=MODEL_REVISIONS.get(repo))
                print(f"\n[prefetch] {repo} in the local cache ({time.time() - start:.0f} s)")
        except Exception as e:  # the models then download when they are first used
            print(f"\n[prefetch] stopped ({type(e).__name__}: {str(e)[:100]})")

    threading.Thread(target=download_all, daemon=True).start()
    print("downloading model weights in the background while you work ...")


def print_environment_report() -> None:
    """Print the library versions and warn when they differ from the measured reference run."""
    versions = {name: _get_version(name) for name in ("torch", "transformers", "sklearn", "datasets", "numpy")}
    environment = {"python": platform.python_version(), **versions, "gpu": _get_device_name()}
    print("ENV", json.dumps(environment))
    for name, expected in EXPECTED_ENV.items():
        found = environment.get(name)
        if found and not found.startswith(expected):
            print(f"   note: {name} {found} differs from our measured run ({expected}): results may differ slightly.")


def _get_device_name() -> str | None:
    if _CUDA is not None:
        return _CUDA.get_device_name(0)
    if _MPS is not None:
        return "Apple Silicon (MPS)"
    return None


def _get_version(module_name: str) -> str | None:
    try:
        return importlib.import_module(module_name).__version__
    except ImportError:
        return None


def free_gpu_memory() -> None:
    """Free the unused Python objects, the cached GPU buffers, and the host memory that a model load left behind."""
    gc.collect()
    if "mlx.core" in sys.modules:  # only when the mlx-lm fallback loaded a model in this kernel
        sys.modules["mlx.core"].clear_cache()
    if _CUDA is not None:
        _CUDA.empty_cache()
        _CUDA.ipc_collect()
    elif _MPS is not None:
        _MPS.empty_cache()
    gc.collect()  # the second pass frees the objects that the first pass released through their finalizers
    _return_host_memory_to_os()


def _return_host_memory_to_os() -> None:
    """glibc keeps the freed memory of a large model load inside the process: on Colab it counts against the RAM."""
    if sys.platform != "linux":
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError) as e:
        logging.getLogger(__name__).debug("malloc_trim is not available: %s", e)


def describe_host_memory() -> str:
    """The RAM (not the GPU memory) that this kernel uses, and the RAM that is still free on the machine."""
    try:
        psutil = importlib.import_module("psutil")
    except ImportError:
        return "RAM n/a"
    used = psutil.Process().memory_info().rss / 1e9
    return f"{used:.1f} GB used by the kernel, {psutil.virtual_memory().available / 1e9:.1f} GB free"


def get_padding_bucket(max_len: int) -> int | None:
    """On MPS, long inputs are padded to a multiple of this length, so that few batch shapes exist. None = off."""
    return _MPS_LONG_INPUT_TOKENS if _is_long_input_on_mps(max_len) else None


def get_micro_batch_size(batch_size: int, max_len: int) -> int:
    """How many items go through the model at once. Smaller than the batch only for long inputs on MPS."""
    return min(batch_size, _MPS_MICRO_BATCH_SIZE) if _is_long_input_on_mps(max_len) else batch_size


def _is_long_input_on_mps(max_len: int) -> bool:
    return DEVICE == "mps" and max_len > _MPS_LONG_INPUT_TOKENS


def trim_gpu_cache() -> None:
    """Release the cached buffers on MPS. Does nothing on CUDA, where the cache does not grow like this."""
    if _MPS is not None:
        _MPS.empty_cache()


def reset_peak_gpu_memory() -> None:
    free_gpu_memory()
    if _CUDA is not None:
        _CUDA.reset_peak_memory_stats()


def get_peak_gpu_memory_gb() -> float | None:
    """The peak on CUDA. MPS has no peak counter: there it is the memory that the Metal driver holds now."""
    if _CUDA is not None:
        return _CUDA.max_memory_allocated() / 1e9
    if _MPS is not None:
        return _MPS.driver_allocated_memory() / 1e9
    return None


def describe_gpu_memory() -> str:
    if _CUDA is not None:
        allocated, reserved = _CUDA.memory_allocated(), _CUDA.memory_reserved()
    elif _MPS is not None:
        allocated, reserved = _MPS.current_allocated_memory(), _MPS.driver_allocated_memory()
    else:
        return "no GPU"
    return f"{allocated / 1e9:.2f} GB allocated / {reserved / 1e9:.2f} GB reserved"


def release_models(namespace: dict[str, Any], *names: str) -> None:
    """Delete the named notebook variables (models, tokenizers) and free the GPU memory and the RAM they used."""
    gpu_before, ram_before = describe_gpu_memory(), describe_host_memory()
    deleted = [name for name in names if namespace.pop(name, None) is not None]
    free_gpu_memory()
    print(
        f"memory checkpoint | deleted: {', '.join(deleted) or 'nothing'} | "
        f"GPU before: {gpu_before} | after: {describe_gpu_memory()}\n"
        f"   RAM before: {ram_before} | after: {describe_host_memory()}"
    )


def measure_latency_ms[T](
    predict: Callable[[list[T]], Any], items: Sequence[T], n: int = 30, warmup: int = 5
) -> tuple[float, float]:
    """p50 and p95 latency of `predict` for one item at a time."""
    for item in items[:warmup]:
        predict([item])
    latencies = []
    for item in items[warmup : warmup + n]:
        _synchronize_device()
        start = time.perf_counter()
        predict([item])
        _synchronize_device()
        latencies.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(latencies, 50)), float(np.percentile(latencies, 95))


def _synchronize_device() -> None:
    if _CUDA is not None:
        _CUDA.synchronize()
    elif _MPS is not None:
        _MPS.synchronize()
