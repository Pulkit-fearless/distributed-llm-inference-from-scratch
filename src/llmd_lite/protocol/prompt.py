"""One prompt-rendering + tokenization path shared by the EPP and every worker.

Why this matters: precise prefix-cache routing only works if the EPP computes *exactly* the
token IDs (and therefore the chained block hashes) that the model server computes. That
requires the same chat template and the same tokenizer on both sides:

- With a HuggingFace tokenizer (MLX backend, or `--tokenizer` on the EPP) chat requests are
  rendered with the model's own `apply_chat_template(..., add_generation_prompt=True)` and
  encoded with `add_special_tokens=False` (the template already contains any special tokens).
- Without one (simulator backend, unit tests) a deterministic fallback template + the
  zero-download regex tokenizer are used on *both* sides.

The EPP prepares a request once (`PreparedPrompt`); every scorer, the KV index, the P/D
decider and P2P lookup read from it. Block hashes are memoized per KV namespace (model +
revision), because pods of different revisions must hash differently (see hashing.py).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from llmd_lite.protocol.hashing import DEFAULT_BLOCK_SIZE, Tokenizer, compute_chained_block_hashes


def _as_dicts(messages: Sequence[Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for m in messages:
        if isinstance(m, dict):
            out.append({"role": str(m.get("role", "user")), "content": str(m.get("content", ""))})
        else:
            out.append({"role": str(m.role), "content": str(m.content)})
    return out


@dataclass
class PreparedPrompt:
    """A request's rendered text + token IDs, computed once; block hashes memoized per namespace."""

    text: str
    token_ids: list[int]
    block_size: int = DEFAULT_BLOCK_SIZE
    _hashes: dict[str, list[str]] = field(default_factory=dict, repr=False)
    hash_computations: int = 0

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    def block_hashes(self, namespace: str) -> list[str]:
        cached = self._hashes.get(namespace)
        if cached is None:
            self.hash_computations += 1
            cached = compute_chained_block_hashes(
                self.token_ids, block_size=self.block_size, namespace=namespace
            )
            self._hashes[namespace] = cached
        return cached


class PromptProcessor:
    """Renders chat messages and tokenizes text exactly like the model server does."""

    def __init__(self, hf_tokenizer: Any = None, *, block_size: int = DEFAULT_BLOCK_SIZE) -> None:
        self.hf_tokenizer = hf_tokenizer
        self.block_size = block_size
        self._fallback = Tokenizer()
        self.encode_calls = 0

    @classmethod
    def from_pretrained(cls, model_id: str, *, block_size: int = DEFAULT_BLOCK_SIZE) -> PromptProcessor:
        from transformers import AutoTokenizer  # optional dependency (installed with mlx-lm)

        return cls(AutoTokenizer.from_pretrained(model_id), block_size=block_size)

    @property
    def uses_model_tokenizer(self) -> bool:
        return self.hf_tokenizer is not None

    def render_chat(self, messages: Sequence[Any]) -> str:
        msgs = _as_dicts(messages)
        if self.hf_tokenizer is not None and getattr(self.hf_tokenizer, "chat_template", None):
            return str(
                self.hf_tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
            )
        parts = [f"<|{m['role']}|>\n{m['content']}" for m in msgs]
        parts.append("<|assistant|>\n")
        return "\n".join(parts)

    def encode(self, text: str) -> list[int]:
        self.encode_calls += 1
        if self.hf_tokenizer is not None:
            return [int(t) for t in self.hf_tokenizer.encode(text, add_special_tokens=False)]
        return self._fallback.encode(text)

    def render(self, *, prompt: str = "", messages: Sequence[Any] | None = None) -> str:
        return self.render_chat(messages) if messages else prompt

    def prepare(self, *, prompt: str = "", messages: Sequence[Any] | None = None) -> PreparedPrompt:
        text = self.render(prompt=prompt, messages=messages)
        return PreparedPrompt(text=text, token_ids=self.encode(text), block_size=self.block_size)
