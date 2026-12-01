"""The Laya decision model (ModernBERT-large encoder + 2-layer decision head) in MLX, for Apple Silicon GPUs.

Import this module only on Apple Silicon: it imports `mlx` at module level.
"""

import json
from pathlib import Path
from typing import cast

import mlx.core as mx
import numpy as np
from mlx import nn

_CHOICE_QTYPE = 0
_HEAD_DIM = 64


class _ModernBertAttention(nn.Module):
    def __init__(self, dims: int, num_heads: int, rope_theta: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.Wqkv = nn.Linear(dims, 3 * dims, bias=False)
        self.Wo = nn.Linear(dims, dims, bias=False)
        self.rope = nn.RoPE(dims // num_heads, traditional=False, base=rope_theta)

    def __call__(self, x: mx.array, mask: mx.array | None) -> mx.array:
        batch, length, dims = x.shape
        qkv = self.Wqkv(x).reshape(batch, length, 3, self.num_heads, dims // self.num_heads).transpose(2, 0, 3, 1, 4)
        q, k, v = self.rope(qkv[0]), self.rope(qkv[1]), qkv[2]
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=(dims // self.num_heads) ** -0.5, mask=mask)
        return self.Wo(out.transpose(0, 2, 1, 3).reshape(batch, length, dims))


class _ModernBertMlp(nn.Module):
    def __init__(self, dims: int, hidden: int) -> None:
        super().__init__()
        self.Wi = nn.Linear(dims, 2 * hidden, bias=False)
        self.Wo = nn.Linear(hidden, dims, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        value, gate = mx.split(self.Wi(x), 2, axis=-1)
        return self.Wo(nn.gelu(value) * gate)


class _ModernBertLayer(nn.Module):
    def __init__(self, config: dict, layer_type: str, first: bool) -> None:
        super().__init__()
        dims, eps = config["hidden_size"], config["norm_eps"]
        # The first layer has no attention norm: the embedding norm comes right before it.
        self.attn_norm = None if first else nn.LayerNorm(dims, eps=eps, bias=False)
        rope_theta = config["rope_parameters"][layer_type]["rope_theta"]
        self.attn = _ModernBertAttention(dims, config["num_attention_heads"], rope_theta)
        self.mlp_norm = nn.LayerNorm(dims, eps=eps, bias=False)
        self.mlp = _ModernBertMlp(dims, config["intermediate_size"])
        self.local = layer_type == "sliding_attention"

    def __call__(self, x: mx.array, global_mask: mx.array | None, local_mask: mx.array) -> mx.array:
        normed = x if self.attn_norm is None else self.attn_norm(x)
        x = x + self.attn(normed, local_mask if self.local else global_mask)
        return x + self.mlp(self.mlp_norm(x))


class _Embeddings(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.tok_embeddings = nn.Embedding(config["vocab_size"], config["hidden_size"])
        self.norm = nn.LayerNorm(config["hidden_size"], eps=config["norm_eps"], bias=False)

    def __call__(self, input_ids: mx.array) -> mx.array:
        return self.norm(self.tok_embeddings(input_ids))


class _ModernBert(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.embeddings = _Embeddings(config)
        self.layers = [
            _ModernBertLayer(config, layer_type, first=i == 0) for i, layer_type in enumerate(config["layer_types"])
        ]
        self.final_norm = nn.LayerNorm(config["hidden_size"], eps=config["norm_eps"], bias=False)
        self.half_window = config["local_attention"] // 2

    def __call__(self, input_ids: mx.array) -> mx.array:
        """One unpadded sequence per call (batch size 1), so the global layers need no mask."""
        x = self.embeddings(input_ids)
        positions = mx.arange(input_ids.shape[1])
        local_mask = mx.abs(positions[:, None] - positions[None, :]) <= self.half_window
        for layer in self.layers:
            x = layer(x, None, local_mask)
        return self.final_norm(x)


class _HeadAttention(nn.Module):
    """`torch.nn.MultiheadAttention` with packed input projection."""

    def __init__(self, dims: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.in_proj_weight = mx.zeros((3 * dims, dims))
        self.in_proj_bias = mx.zeros((3 * dims,))
        self.out_proj = nn.Linear(dims, dims)

    def __call__(self, x: mx.array) -> mx.array:
        batch, length, dims = x.shape
        qkv = x @ self.in_proj_weight.T + self.in_proj_bias
        qkv = qkv.reshape(batch, length, 3, self.num_heads, dims // self.num_heads).transpose(2, 0, 3, 1, 4)
        out = mx.fast.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], scale=(dims // self.num_heads) ** -0.5)
        return self.out_proj(out.transpose(0, 2, 1, 3).reshape(batch, length, dims))


class _HeadLayer(nn.Module):
    """`torch.nn.TransformerEncoderLayer(norm_first=True)` with the default ReLU feed-forward."""

    def __init__(self, dims: int, num_heads: int) -> None:
        super().__init__()
        self.self_attn = _HeadAttention(dims, num_heads)
        self.linear1 = nn.Linear(dims, 4 * dims)
        self.linear2 = nn.Linear(4 * dims, dims)
        self.norm1 = nn.LayerNorm(dims)
        self.norm2 = nn.LayerNorm(dims)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.self_attn(self.norm1(x))
        return x + self.linear2(nn.relu(self.linear1(self.norm2(x))))


class _Head(nn.Module):
    def __init__(self, dims: int, num_layers: int) -> None:
        super().__init__()
        self.layers = [_HeadLayer(dims, dims // _HEAD_DIM) for _ in range(num_layers)]


class _Scorer(nn.Module):
    def __init__(self, dims: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dims)
        self.hidden = nn.Linear(dims, dims)
        self.out = nn.Linear(dims, 1)

    def __call__(self, x: mx.array) -> mx.array:
        return self.out(nn.gelu(self.hidden(self.norm(x)))).squeeze(-1)


class LayaMlx(nn.Module):
    """Raw option logits for one choice question: the model of `laya.common.DecisionModel`, without the act head."""

    def __init__(self, encoder_config: dict, head_layers: int) -> None:
        super().__init__()
        dims = encoder_config["hidden_size"]
        self.encoder = _ModernBert(encoder_config)
        self.type_emb = nn.Embedding(3, dims)
        self.head = _Head(dims, head_layers)
        self.scorer = _Scorer(dims)

    def __call__(self, input_ids: mx.array, markers: mx.array) -> mx.array:
        x = self.encoder(input_ids) + self.type_emb.weight[_CHOICE_QTYPE]
        for layer in self.head.layers:
            x = layer(x)
        return self.scorer(x[:, markers])


_SCORER_KEYS = {"scorer.0.": "scorer.norm.", "scorer.1.": "scorer.hidden.", "scorer.3.": "scorer.out."}


def _rename_scorer_key(key: str) -> str:
    """`torch.nn.Sequential` numbers its modules; `_Scorer` names them."""
    return next((new + key.removeprefix(old) for old, new in _SCORER_KEYS.items() if key.startswith(old)), key)


def load_laya_mlx(checkpoint_dir: Path, dtype: mx.Dtype = mx.bfloat16) -> LayaMlx:
    """Load `model.safetensors` of a Laya checkpoint. The act head and the temperatures are not needed here."""
    encoder_config = json.loads((checkpoint_dir / "encoder" / "config.json").read_text())
    agent_config = json.loads((checkpoint_dir / "rl_agent_config.json").read_text())
    model = LayaMlx(encoder_config, agent_config.get("head_layers", 2))
    checkpoint = cast(dict[str, mx.array], mx.load(str(checkpoint_dir / "model.safetensors")))
    weights = [
        (_rename_scorer_key(key), value.astype(dtype))
        for key, value in checkpoint.items()
        if not key.startswith(("act_head.", "temperature"))
    ]
    model.load_weights(weights, strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model


def quantize_encoder(model: LayaMlx, mode: str) -> None:
    """Quantize the linear layers of the encoder. The embeddings, the decision head and the scorer stay unquantized."""
    if mode == "mxfp8":
        nn.quantize(model.encoder, mode="mxfp8", class_predicate=lambda _path, module: isinstance(module, nn.Linear))
    elif mode == "q8":
        nn.quantize(
            model.encoder, group_size=64, bits=8, class_predicate=lambda _path, module: isinstance(module, nn.Linear)
        )
    else:
        raise ValueError(f"unknown quantization mode {mode!r}")
    mx.eval(model.parameters())


def predict_option_logits(model: LayaMlx, input_ids: list[int], markers: list[int]) -> np.ndarray:
    logits = model(mx.array([input_ids]), mx.array(markers))
    return np.array(logits.astype(mx.float32))[0]


def get_peak_memory_bytes() -> int:
    return mx.get_peak_memory()
