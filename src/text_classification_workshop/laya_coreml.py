"""The Laya decision model as a Core ML program (Apple Silicon, `gpu` + `mlx` extras).

The first use exports the model from the official `laya` checkpoint (about 1 min, 705 MB on disk). Later runs load
only the Core ML program, the tokenizer and the token embedding table, not the PyTorch model. One program serves every
question with up to `MAX_OPTIONS` options.
This module needs torch and coremltools at import time: import it only on Apple Silicon.
"""

import gc
import json
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import coremltools as ct
import numpy as np
import torch
from laya.agent import Agent
from laya.common import DecisionModel, build_sequence
from torch.nn import functional
from transformers import AutoTokenizer, ModernBertModel, PreTrainedTokenizerBase
from transformers.models.modernbert.modeling_modernbert import ModernBertEncoderLayer

from text_classification_workshop.config import LAYA_COREML_CACHE_DIR, LAYA_HEAD_MAX_LEN, LAYA_MAX_LEN, LAYA_REPO
from text_classification_workshop.data import Option
from text_classification_workshop.laya_decision import (
    CHOICE_QTYPE,
    LayaTemperatures,
    apply_temperature_to_logits,
    load_temperatures,
    save_temperatures,
)
from text_classification_workshop.reference_run import MODEL_REVISIONS

_MASK_PENALTY = 1e4  # additive attention mask: fits fp16, unlike -inf after the bias sums
# The program reads a fixed number of marker positions; unused slots are padded and their logits dropped.
MAX_OPTIONS = 32


class TorchLaya(torch.nn.Module):
    """`laya.common.DecisionModel` for one choice question (batch size 1), without the act head.

    The ModernBERT forward pass is written out with plain PyTorch ops on the same weights, because coremltools cannot
    convert the mask code of `transformers`. It gives the same logits as the official model.
    """

    def __init__(self, decision_model: DecisionModel) -> None:
        super().__init__()
        self.encoder = cast(ModernBertModel, decision_model.encoder)
        self.type_emb = decision_model.type_emb
        if decision_model.head is None:
            raise ValueError("this Laya checkpoint has no decision head layers")
        self.head_layers = decision_model.head.layers
        self.scorer = decision_model.scorer
        config = self.encoder.config
        self.num_heads = config.num_attention_heads
        self.half_window = config.local_attention // 2
        self.head_dim = config.hidden_size // self.num_heads
        if config.layer_types is None or config.rope_parameters is None:
            raise ValueError("the encoder config has no per-layer attention types or RoPE parameters")
        self.layer_types: list[str] = list(config.layer_types)
        self.rope_thetas: dict[str, float] = {
            name: params["rope_theta"] for name, params in config.rope_parameters.items()
        }

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.encoder.embeddings.tok_embeddings(input_ids)

    def forward(self, embeddings: torch.Tensor, attention_mask: torch.Tensor, markers: torch.Tensor) -> torch.Tensor:
        """`embeddings` are the token embeddings (`embed`). The lookup stays outside the Core ML program: the
        Neural Engine does not take the 50,368-row embedding table, and on the GPU it saves nothing to keep it in."""
        padding_bias = (attention_mask.float() - 1.0)[:, None, None, :] * _MASK_PENALTY
        h = self._encode(embeddings, padding_bias)
        h = h + self.type_emb.weight[CHOICE_QTYPE]
        for layer in self.head_layers:
            h = h + self._attend_head(layer.self_attn, layer.norm1(h), padding_bias)
            h = h + layer.linear2(functional.relu(layer.linear1(layer.norm2(h))))
        return self.scorer(h[:, markers[0]]).squeeze(-1)

    def _encode(self, embeddings: torch.Tensor, padding_bias: torch.Tensor) -> torch.Tensor:
        encoder = self.encoder
        h = encoder.embeddings.norm(embeddings)
        # Shape-free ops only (no `.shape` arithmetic): coremltools fails on the traced size casts.
        positions = torch.cumsum(torch.ones_like(embeddings[0, :, 0]), dim=0) - 1
        outside_band = ((positions[:, None] - positions[None, :]).abs() > self.half_window).float() * -_MASK_PENALTY
        masks = {"full_attention": padding_bias, "sliding_attention": padding_bias + outside_band}
        rotations = {name: self._get_rope(positions, theta) for name, theta in self.rope_thetas.items()}
        layers = cast(list[ModernBertEncoderLayer], list(encoder.layers))
        for layer, layer_type in zip(layers, self.layer_types, strict=True):
            attention = layer.attn
            normed = layer.attn_norm(h)
            qkv = attention.Wqkv(normed).view(1, -1, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            cos, sin = rotations[layer_type]
            q, k = q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin
            out = functional.scaled_dot_product_attention(q, k, v, attn_mask=masks[layer_type])
            h = h + attention.Wo(out.transpose(1, 2).reshape(1, -1, self.num_heads * self.head_dim))
            value, gate = layer.mlp.Wi(layer.mlp_norm(h)).chunk(2, dim=-1)
            h = h + layer.mlp.Wo(functional.gelu(value) * gate)
        return encoder.final_norm(h)

    def _get_rope(self, positions: torch.Tensor, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
        steps = torch.arange(0, self.head_dim, 2, device=positions.device).float() / self.head_dim
        angles = positions.float()[:, None] * (1.0 / theta**steps)[None, :]
        angles = torch.cat([angles, angles], dim=-1)
        return angles.cos(), angles.sin()

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        first, second = x.chunk(2, dim=-1)
        return torch.cat([-second, first], dim=-1)

    @staticmethod
    def _attend_head(attention: torch.nn.MultiheadAttention, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        qkv = functional.linear(x, attention.in_proj_weight, attention.in_proj_bias)
        qkv = qkv.view(1, -1, 3, attention.num_heads, attention.head_dim).permute(2, 0, 3, 1, 4)
        out = functional.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=bias)
        return attention.out_proj(out.transpose(1, 2).reshape(1, -1, attention.embed_dim))


def export_coreml_program(model: TorchLaya, path: Path, length: int, num_options: int = MAX_OPTIONS) -> None:
    """Trace the PyTorch model on the CPU (fp32) and convert it to an fp16 ML Program with a fixed padded length."""
    dims = model.num_heads * model.head_dim
    example = (
        torch.zeros((1, length, dims)),
        torch.ones((1, length), dtype=torch.int32),
        torch.arange(num_options, dtype=torch.int32)[None, :],
    )
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
    program = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="embeddings", shape=(1, length, dims), dtype=np.float16),
            ct.TensorType(name="attention_mask", shape=(1, length), dtype=np.int32),
            ct.TensorType(name="markers", shape=(1, num_options), dtype=np.int32),
        ],
        outputs=[ct.TensorType(name="logits")],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    program.save(str(path))


class LayaCoreMLClassifier:
    """Tokenize with the `laya` package, run the Core ML program, and apply the checkpoint's temperature.

    Every item is padded to `max_len` tokens, because a Core ML program has a fixed input shape.
    """

    def __init__(
        self,
        compute_units: str = "CPU_AND_GPU",
        max_len: int = LAYA_MAX_LEN,
        head_max_len: int = LAYA_HEAD_MAX_LEN,
        cache_dir: Path = LAYA_COREML_CACHE_DIR,
    ) -> None:
        self.name = f"Laya (Core ML, {compute_units})"
        self._compute_units = getattr(ct.ComputeUnit, compute_units)
        self._max_len, self._head_max_len = max_len, head_max_len
        self._dir = cache_dir / MODEL_REVISIONS[LAYA_REPO][:12]
        program_path = self._dir / f"laya_len{max_len}_opt{MAX_OPTIONS}.mlpackage"
        if not (self._dir / "embeddings.npy").exists() or not program_path.exists():
            print("exporting Laya to Core ML (about 1 min, once) ...")
            self._export(program_path)
        self._program = ct.models.MLModel(str(program_path), compute_units=self._compute_units)
        self._tokenizer = cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(str(self._dir / "tokenizer")))
        self._embeddings: np.ndarray = np.load(self._dir / "embeddings.npy", mmap_mode="r")
        self._temperatures: LayaTemperatures = load_temperatures(self._dir / "temperatures.json")
        print(f"loaded {LAYA_REPO} as a Core ML program from {self._dir}")

    def __call__(self, states: Sequence[str], options: list[Option], question: str) -> np.ndarray:
        internal_question = {"t": "choice", "ins": question, "crit": {o["name"]: o["description"] for o in options}}
        if len(options) > MAX_OPTIONS:
            raise ValueError(f"the Core ML program takes at most {MAX_OPTIONS} options, got {len(options)}")
        rows = []
        for state in states:
            input_ids, markers = build_sequence(
                self._tokenizer, state, internal_question, self._max_len, self._head_max_len
            )
            if len(markers) != len(options):
                raise ValueError(f"only {len(markers)} of {len(options)} options fit in max_len={self._max_len}")
            rows.append(apply_temperature_to_logits(self._predict_logits(input_ids, markers), self._temperatures))
        return np.array(rows)

    def _predict_logits(self, input_ids: list[int], markers: list[int]) -> np.ndarray:
        padding = self._max_len - len(input_ids)
        pad_id = cast(int, self._tokenizer.pad_token_id)
        inputs = {
            "embeddings": self._embeddings[input_ids + [pad_id] * padding][None, :, :],
            "attention_mask": np.array([[1] * len(input_ids) + [0] * padding], dtype=np.int32),
            "markers": np.array([markers + [0] * (MAX_OPTIONS - len(markers))], dtype=np.int32),
        }
        logits = np.asarray(self._program.predict(inputs)["logits"], dtype=np.float32)[0]
        return logits[: len(markers)]

    def _export(self, program_path: Path) -> None:
        with _load_torch_laya() as (model, agent):
            export_coreml_program(model, program_path, self._max_len)
            self._dir.mkdir(parents=True, exist_ok=True)
            agent.tok.save_pretrained(str(self._dir / "tokenizer"))
            np.save(
                self._dir / "embeddings.npy",
                model.encoder.embeddings.tok_embeddings.weight.detach().numpy().astype(np.float16),
            )
            save_temperatures(
                LayaTemperatures(
                    temperature=list(agent.temperature), temperature_by_options=dict(agent.temperature_by_options)
                ),
                self._dir / "temperatures.json",
            )
            (self._dir / "source.json").write_text(
                json.dumps({"repo": LAYA_REPO, "revision": MODEL_REVISIONS[LAYA_REPO]})
            )


@contextmanager
def _load_torch_laya() -> Generator[tuple[TorchLaya, Agent]]:
    """The PyTorch model in fp32 on the CPU, only for the export. It is freed afterwards (about 1.7 GB)."""
    agent = Agent(LAYA_REPO, revision=MODEL_REVISIONS[LAYA_REPO], device="cpu")
    model = TorchLaya(cast(DecisionModel, agent.model)).float().eval()
    try:
        yield model, agent
    finally:
        del model, agent
        gc.collect()
