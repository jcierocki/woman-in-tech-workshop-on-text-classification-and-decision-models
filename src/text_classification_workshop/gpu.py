"""Run modes, GPU memory, latency and the environment report. torch is optional: without CUDA nothing runs live."""

import gc
import importlib
import json
import platform
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from huggingface_hub import snapshot_download

from text_classification_workshop.config import ENCODER_REPO, EXPECTED_ENV, KAI_REPO, LIMITS, MODEL_REVISIONS

try:
    import torch
except ImportError:  # local CPU-only setup without the `gpu` extra
    torch = None

_CUDA = torch.cuda if torch is not None and torch.cuda.is_available() else None


def resolve_run_mode(requested: str) -> str:
    """Return the requested run mode, or "results" when there is no CUDA GPU."""
    if requested not in LIMITS:
        raise ValueError(f"RUN_MODE must be one of {list(LIMITS)}")
    if requested != "results" and _CUDA is None:
        print(
            "="
            * 100
            + "\n== NO GPU FOUND -> RUN_MODE = 'results'. Models are NOT run: their cells print a note, and the\n"
            "== scoreboard uses our reference results (T4, full test sets). TF-IDF still runs live on the CPU.\n"
            "== To run the models: Runtime -> Change runtime type -> T4 GPU, then run all again.\n" + "=" * 100
        )
        return "results"
    return requested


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


def prefetch_models_in_background(run_mode: str, llm_name: str) -> None:
    """Download the model weights while the participants work (ModernBERT ~26 s, Qwen3.5-4B ~110 s on Colab)."""
    if run_mode == "results":
        return

    def download_all() -> None:
        try:
            for repo in (ENCODER_REPO, KAI_REPO, llm_name):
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
    environment = {"python": platform.python_version(), **versions, "gpu": _CUDA.get_device_name(0) if _CUDA else None}
    print("ENV", json.dumps(environment))
    for name, expected in EXPECTED_ENV.items():
        found = environment.get(name)
        if found and not found.startswith(expected):
            print(f"   note: {name} {found} differs from our measured run ({expected}): results may differ slightly.")


def _get_version(module_name: str) -> str | None:
    try:
        return importlib.import_module(module_name).__version__
    except ImportError:
        return None


def free_gpu_memory() -> None:
    gc.collect()
    if _CUDA is not None:
        _CUDA.empty_cache()


def reset_peak_gpu_memory() -> None:
    free_gpu_memory()
    if _CUDA is not None:
        _CUDA.reset_peak_memory_stats()


def get_peak_gpu_memory_gb() -> float | None:
    return _CUDA.max_memory_allocated() / 1e9 if _CUDA is not None else None


def describe_gpu_memory() -> str:
    if _CUDA is None:
        return "no GPU"
    return f"{_CUDA.memory_allocated() / 1e9:.2f} GB allocated / {_CUDA.memory_reserved() / 1e9:.2f} GB reserved"


def release_models(namespace: dict[str, Any], *names: str) -> None:
    """Delete the named notebook variables (models, tokenizers) and free the GPU memory they used."""
    before = describe_gpu_memory()
    deleted = [name for name in names if namespace.pop(name, None) is not None]
    free_gpu_memory()
    print(
        f"memory checkpoint | deleted: {', '.join(deleted) or 'nothing'} | "
        f"GPU before: {before} | after: {describe_gpu_memory()}"
    )


def measure_latency_ms[T](
    predict: Callable[[list[T]], Any], items: Sequence[T], n: int = 30, warmup: int = 5
) -> tuple[float, float]:
    """p50 and p95 latency of `predict` for one item at a time."""
    for item in items[:warmup]:
        predict([item])
    latencies = []
    for item in items[warmup : warmup + n]:
        _synchronize_cuda()
        start = time.perf_counter()
        predict([item])
        _synchronize_cuda()
        latencies.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(latencies, 50)), float(np.percentile(latencies, 95))


def _synchronize_cuda() -> None:
    if _CUDA is not None:
        _CUDA.synchronize()
