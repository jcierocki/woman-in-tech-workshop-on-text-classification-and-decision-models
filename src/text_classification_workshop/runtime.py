"""Run modes, GPU memory and latency helpers.

`torch` is optional: without it (or without a CUDA GPU) the notebook runs in "results" mode.
"""

import gc
import importlib
import importlib.util
import json
import platform
import random
import threading
import time
import traceback
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from text_classification_workshop.config import EXPECTED_ENV, LIMITS, LLM_NAME, MODEL_REVISIONS, RunLimits
from text_classification_workshop.session import SESSION

try:
    import torch

    HAS_CUDA = bool(torch.cuda.is_available())
except ImportError:
    torch = None
    HAS_CUDA = False


def _is_colab() -> bool:
    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:  # no `google` package at all
        return False


IN_COLAB = _is_colab()


def get_default_data_dir() -> Path:
    """`/content/data` on Colab, `./workshop_data` elsewhere."""
    return Path("/content/data") if IN_COLAB else Path.cwd() / "workshop_data"


def _get_version(module_name: str) -> str | None:
    try:
        return str(importlib.import_module(module_name).__version__)
    except (ImportError, AttributeError):
        return None


def get_gpu_name() -> str | None:
    return torch.cuda.get_device_name(0) if HAS_CUDA and torch is not None else None


def print_environment_report() -> dict[str, str | None]:
    """Print the library versions and warn when they differ from the measured reference run."""
    env = {
        "python": platform.python_version(),
        "torch": _get_version("torch"),
        "transformers": _get_version("transformers"),
        "sklearn": _get_version("sklearn"),
        "datasets": _get_version("datasets"),
        "numpy": np.__version__,
        "gpu": get_gpu_name(),
    }
    print("ENV", json.dumps(env))
    for name, expected in EXPECTED_ENV.items():
        got = env.get(name)
        if got and not got.startswith(expected):
            print(f"   note: {name} {got} differs from our measured run ({expected}): results may differ slightly.")
    return env


def resolve_mode(requested: str) -> str:
    """Return the run mode: full / subset / results. Without a CUDA GPU it is always "results", with a banner."""
    if requested not in LIMITS:
        raise ValueError(f"RUN_MODE must be one of {list(LIMITS)}")
    if requested != "results" and not HAS_CUDA:
        print(
            "="
            * 100
            + "\n== NO GPU FOUND -> RUN_MODE = 'results'. Models are NOT run: their cells print a note, and the\n"
            "== scoreboard uses our static reference results (T4, full test sets). TF-IDF still runs live on the CPU.\n"
            "== To run the models: Runtime -> Change runtime type -> T4 GPU, then run all again.\n" + "=" * 100
        )
        return "results"
    return requested


def start_session(requested_mode: str, data_dir: Path | None = None) -> tuple[str, RunLimits, str]:
    """Seed the RNGs, resolve the run mode and store it in the session.

    Returns:
        The run mode, its limits and the name of the chat LLM to use.
    """
    warnings.filterwarnings("ignore")
    random.seed(SESSION.seed)
    np.random.seed(SESSION.seed)  # noqa: NPY002 - the reference runs seeded the legacy global RNG
    print("python", platform.python_version(), "| cuda:", HAS_CUDA, "|", get_gpu_name() or "NO GPU")
    SESSION.run_mode = resolve_mode(requested_mode)
    SESSION.limits = LIMITS[SESSION.run_mode]
    SESSION.data_dir = data_dir or get_default_data_dir()
    SESSION.data_dir.mkdir(parents=True, exist_ok=True)
    llm_name = SESSION.limits.llm or LLM_NAME
    print("RUN_MODE =", SESSION.run_mode, "| limits:", SESSION.limits)
    return SESSION.run_mode, SESSION.limits, llm_name


def is_gpu_live() -> bool:
    return SESSION.run_mode != "results" and HAS_CUDA


def run_live[T](name: str, fn: Callable[[], T]) -> T | None:
    """Run a GPU step if the run mode allows it.

    Returns:
        The result of `fn`, or None when the step was skipped or failed (the static reference row stands in).
    """
    if not is_gpu_live():
        print(f"[results mode] {name}: not run - see the static reference rows")
        return None
    t0 = time.time()
    try:
        out = fn()
    except Exception as e:
        traceback.print_exc(limit=2)
        print(
            f"[failed] {name} ({type(e).__name__}: {str(e)[:160]}) - the notebook continues; the static row stands in"
        )
        free_gpu()
        return None
    print(f"[live] {name} done in {time.time() - t0:.0f} s")
    return out


def prefetch_models_in_background(llm_name: str) -> None:
    """Download the model weights in a background thread while the participants work (GPU run modes only)."""
    if not is_gpu_live():
        return

    def _prefetch() -> None:
        try:
            from huggingface_hub import snapshot_download  # noqa: PLC0415 - heavy import, only needed on a GPU

            for repo in ("answerdotai/ModernBERT-base", "vllm-sr/Decision-2.0-Kai-0.6B", llm_name):
                t0 = time.time()
                snapshot_download(repo, revision=MODEL_REVISIONS.get(repo))
                print(f"\n[prefetch] {repo} in the local cache ({time.time() - t0:.0f} s)")
        except Exception as e:
            print(f"\n[prefetch] stopped ({type(e).__name__}: {str(e)[:100]}): models download when first used")

    threading.Thread(target=_prefetch, daemon=True).start()  # ModernBERT 26 s, Qwen3.5-4B 110 s (measured on Colab)
    print("downloading model weights in the background while you work ...")


# ------------------------------------------------------------------ memory and latency


def free_gpu() -> None:
    gc.collect()
    if HAS_CUDA and torch is not None:
        torch.cuda.empty_cache()


def vram_reset() -> None:
    if HAS_CUDA and torch is not None:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def vram_peak_gb() -> float | None:
    return float(torch.cuda.max_memory_allocated() / 1e9) if HAS_CUDA and torch is not None else None


def vram_str() -> str:
    if not HAS_CUDA or torch is None:
        return "no GPU"
    return (
        f"{torch.cuda.memory_allocated() / 1e9:.2f} GB allocated / {torch.cuda.memory_reserved() / 1e9:.2f} GB reserved"
    )


def release(*names: str) -> None:
    """Delete the named notebook variables (models, tokenizers), run the garbage collector, empty the CUDA cache."""
    before = vram_str()
    namespace = _get_notebook_namespace()
    gone = [name for name in names if name in namespace]
    for name in gone:
        del namespace[name]
    free_gpu()
    print(f"memory checkpoint | deleted: {', '.join(gone) or 'nothing'} | GPU before: {before} | after: {vram_str()}")


def _get_notebook_namespace() -> dict[str, Any]:
    try:
        from IPython import get_ipython  # noqa: PLC0415 - IPython exists only inside a notebook
    except ImportError:
        return {}
    shell = get_ipython()
    return cast(dict[str, Any], shell.user_ns) if shell is not None else {}


def time_single[T](fn: Callable[[list[T]], Any], items: Sequence[T], n: int = 30, warm: int = 5) -> tuple[float, float]:
    """Batch=1 latency in ms.

    Returns:
        (p50, p95). `fn` takes a list with one item.
    """
    for item in items[:warm]:
        fn([item])
    times = []
    for item in items[warm : warm + n]:
        _synchronize_cuda()
        t = time.perf_counter()
        fn([item])
        _synchronize_cuda()
        times.append((time.perf_counter() - t) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def _synchronize_cuda() -> None:
    if HAS_CUDA and torch is not None:
        torch.cuda.synchronize()


def dtype_kw(dtype: Any) -> dict[str, Any]:  # noqa: ANN401 - a torch.dtype; torch is optional
    """transformers 5 renamed `torch_dtype` to `dtype`."""
    import transformers  # noqa: PLC0415 - optional GPU dependency

    return {"dtype": dtype} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": dtype}  # noqa: PLR2004
