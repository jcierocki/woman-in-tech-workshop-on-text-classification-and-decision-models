"""A chat LLM as a classifier on MLX, inside the notebook kernel (Apple Silicon, `mlx` extra).

It is the low-memory alternative to the vllm-metal server: no second process, but also no prefix cache, so every
item pays for the full prompt. This module needs mlx at import time: import it only on Apple Silicon.
"""

from collections.abc import Callable, Sequence
from typing import cast

import mlx.core as mx
import numpy as np
from mlx_lm import load

from text_classification_workshop.data import Option
from text_classification_workshop.reference_run import LETTERS, MODEL_REVISIONS

type ChatMessages = Callable[[str, list[Option], str], list[dict[str, str]]]
type LetterProbs = Callable[[np.ndarray, list[int]], np.ndarray]

_MAX_PROMPT_TOKENS = 3072  # the same limit as on the T4: a longer prompt is cut at the start


class MlxLLM:
    """One forward pass per item, then `letter_probs` over the next-token logits of the option letters."""

    def __init__(self, repo: str, chat_messages: ChatMessages, letter_probs: LetterProbs) -> None:
        self.name = repo
        self._chat_messages = chat_messages
        self._letter_probs = letter_probs
        loaded = load(repo, revision=MODEL_REVISIONS.get(repo))  # typed by mlx-lm: (nn.Module, TokenizerWrapper)
        model, self._tokenizer = loaded[0], loaded[1]
        # nn.Module has no typed __call__: every model class defines its own. Token ids (1, n) -> logits (1, n, vocab).
        self._compute_logits = cast(Callable[[mx.array], mx.array], model)
        letter_tokens = list(map(self._encode, LETTERS))
        if any(len(tokens) != 1 for tokens in letter_tokens):
            raise RuntimeError("an option letter is not a single token")
        self._letter_ids = [tokens[0] for tokens in letter_tokens]
        print(f"loaded {repo} with mlx-lm | MLX memory: {mx.get_active_memory() / 1e9:.1f} GB")

    def predict_proba(self, states: Sequence[str], options: list[Option], question: str) -> np.ndarray:
        logits = np.stack([self._get_next_token_logits(state, options, question) for state in states])
        return self._letter_probs(logits, self._letter_ids[: len(options)])

    def _get_next_token_logits(self, state: str, options: list[Option], question: str) -> np.ndarray:
        # mlx-lm does not annotate the tokenizer methods, so their results are cast.
        prompt = cast(
            str,
            self._tokenizer.apply_chat_template(
                self._chat_messages(state, options, question),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ),
        )
        token_ids = self._encode(prompt)[-_MAX_PROMPT_TOKENS:]
        last_logits = self._compute_logits(mx.array([token_ids]))[0, -1, :]
        return np.array(last_logits.astype(mx.float32))

    def _encode(self, text: str) -> list[int]:
        return cast(list[int], self._tokenizer.encode(text, add_special_tokens=False))
