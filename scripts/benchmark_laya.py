"""Measure the Laya decision model on both workshop tasks: the `laya` package (PyTorch), Core ML or MLX.

Example on a Mac: `uv run --extra gpu --extra mlx python scripts/benchmark_laya.py --backend coreml`.
It prints one result row per task, in the columns of `resources/reference_results.csv`.
The `package` and `coreml` backends are the ones of `laya_decision.py`; `mlx` is an experimental port in `laya_mlx.py`.
"""

import argparse
import csv
import functools
import resource
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

from text_classification_workshop.config import LAYA_HEAD_MAX_LEN, LAYA_MAX_LEN, LAYA_REPO
from text_classification_workshop.data import Option, Task, build_tasks, check_test_sets
from text_classification_workshop.laya_decision import (
    LayaClassifier,
    LayaPackageClassifier,
    LayaTemperatures,
    apply_temperature_to_logits,
)
from text_classification_workshop.reference_run import MODEL_REVISIONS
from text_classification_workshop.scoreboard import DEFAULT_COLUMNS, Scoreboard
from text_classification_workshop.solutions import reference_flip_stats
from text_classification_workshop.zero_shot import run_zero_shot

_FLIP_ITEMS = 100  # the order flip of the reference rows is measured on the first 100 test items

type LogitsFunction = Callable[[list[int], list[int]], np.ndarray]


def rewrite_options(options: list[Option], option_text: str) -> list[Option]:
    """`first-sentence`: the routing descriptions lose their example messages. `name`: no description at all."""
    if option_text == "name":
        return [Option(name=o["name"], description="") for o in options]
    if option_text == "first-sentence":
        return [Option(name=o["name"], description=o["description"].split(". ")[0].rstrip(".") + ".") for o in options]
    return options


class MlxLayaClassifier:
    """The experimental MLX port: tokenization and temperatures of the `laya` package, forward pass in MLX."""

    def __init__(self, dtype: str, quant: str, max_len: int, head_max_len: int) -> None:
        from laya.agent import Agent

        agent = Agent(LAYA_REPO, revision=MODEL_REVISIONS[LAYA_REPO], device="cpu")
        self._tokenizer = agent.tok
        self._temperatures = LayaTemperatures(
            temperature=list(agent.temperature), temperature_by_options=dict(agent.temperature_by_options)
        )
        del agent
        self.name = f"Laya (MLX, {dtype}, {quant})"
        self._option_logits = _load_mlx_logits(dtype, quant)
        self._max_len, self._head_max_len = max_len, head_max_len

    def __call__(self, states: Sequence[str], options: list[Option], question: str) -> np.ndarray:
        from laya.common import build_sequence

        internal_question = {"t": "choice", "ins": question, "crit": {o["name"]: o["description"] for o in options}}
        rows = []
        for state in states:
            input_ids, markers = build_sequence(
                self._tokenizer, state, internal_question, self._max_len, self._head_max_len
            )
            rows.append(apply_temperature_to_logits(self._option_logits(input_ids, markers), self._temperatures))
        return np.array(rows)


@functools.cache  # one model for both tasks
def _load_mlx_logits(dtype: str, quant: str) -> LogitsFunction:
    import laya_mlx  # Apple Silicon only
    import mlx.core as mx

    checkpoint_dir = Path(
        snapshot_download(LAYA_REPO, revision=MODEL_REVISIONS[LAYA_REPO], allow_patterns=["*.json", "*.safetensors"])
    )
    model = laya_mlx.load_laya_mlx(checkpoint_dir, {"bf16": mx.bfloat16, "fp16": mx.float16}.get(dtype, mx.float32))
    if quant != "none":
        laya_mlx.quantize_encoder(model, quant)
    return lambda input_ids, markers: laya_mlx.predict_option_logits(model, input_ids, markers)


def get_peak_rss_mb() -> float:
    """Peak resident memory of this process (`ru_maxrss` is in bytes on macOS)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def get_backend_peak_mb(backend: str) -> float | None:
    """Peak memory of the MLX allocator or the PyTorch MPS driver. Core ML has no such counter: use the RSS."""
    if backend == "mlx":
        import laya_mlx

        return laya_mlx.get_peak_memory_bytes() / 1024 / 1024
    if backend == "package":
        import torch

        if torch.backends.mps.is_available():
            return torch.mps.driver_allocated_memory() / 1024 / 1024
    return None


def measure_task(
    board: Scoreboard, model_name: str, classifier: LayaClassifier, task: Task, options: list[Option], limit: int | None
) -> None:
    states = task["test_states"][:limit]
    start = time.time()
    probs, latencies_ms = run_zero_shot(classifier, task, states, options=options)
    reversed_probs, _ = run_zero_shot(classifier, task, states[:_FLIP_ITEMS], perm=task["perm"][::-1], options=options)
    flip = reference_flip_stats(probs[:_FLIP_ITEMS], reversed_probs)["flip_rate"]
    board.add(task, model_name, probs, n_train=0, p50_ms=float(np.percentile(latencies_ms, 50)), order_flip=flip)
    print(f"   {task['name']}: {len(states)} items in {time.time() - start:.0f} s")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["package", "coreml", "mlx"], default="package")
    parser.add_argument("--device", default=None, help="package backend: cuda, mps or cpu (default: the package's)")
    parser.add_argument("--compute-units", default="CPU_AND_GPU", help="coreml backend: CPU_AND_GPU, CPU_AND_NE, ALL")
    parser.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp16", help="mlx backend")
    parser.add_argument("--quant", choices=["none", "mxfp8", "q8"], default="none", help="mlx backend")
    parser.add_argument("--max-len", type=int, default=LAYA_MAX_LEN)
    parser.add_argument("--head-max-len", type=int, default=LAYA_HEAD_MAX_LEN)
    parser.add_argument("--option-text", choices=["full", "first-sentence", "name"], default="full")
    parser.add_argument("--tasks", nargs="+", choices=["spam", "route"], default=["spam", "route"])
    parser.add_argument("--limit", type=int, default=None, help="only the first N test items")
    parser.add_argument("--output", type=Path, default=None, help="append the rows to this CSV file")
    return parser.parse_args(argv)


def load_classifier(args: argparse.Namespace) -> LayaClassifier:
    if args.backend == "package":
        return LayaPackageClassifier(args.device, args.max_len, args.head_max_len)
    if args.backend == "coreml":
        from text_classification_workshop.laya_coreml import LayaCoreMLClassifier  # Apple Silicon only

        return LayaCoreMLClassifier(args.compute_units, args.max_len, args.head_max_len)
    return MlxLayaClassifier(args.dtype, args.quant, args.max_len, args.head_max_len)


def write_rows(board: Scoreboard, output: Path | None) -> None:
    columns = [*DEFAULT_COLUMNS[:-1], "peak_rss_mb", "backend_peak_mb"]
    writer = csv.DictWriter(sys.stdout, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(board.rows.values())
    if output is not None:
        new_file = not output.exists()
        with output.open("a", newline="") as file:
            file_writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            if new_file:
                file_writer.writeheader()
            file_writer.writerows(board.rows.values())


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    tasks = build_tasks()
    check_test_sets(tasks)
    classifier = load_classifier(args)
    board = Scoreboard()
    for name in args.tasks:
        options = rewrite_options(tasks[name]["options"], args.option_text)
        model_name = f"{classifier.name}, len {args.max_len}/{args.head_max_len}"
        if args.option_text != "full":
            model_name += f", options: {args.option_text}"
        measure_task(board, model_name, classifier, tasks[name], options, args.limit)
        board.set_metric(name, model_name, "peak_rss_mb", get_peak_rss_mb())
        if (backend_peak_mb := get_backend_peak_mb(args.backend)) is not None:
            board.set_metric(name, model_name, "backend_peak_mb", backend_peak_mb)
    write_rows(board, args.output)


if __name__ == "__main__":
    main()
