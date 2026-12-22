"""Exact deterministic tokenization and chained KV-cache block hashing.

First principles:
In paged attention (vLLM / SGLang / llm-d), KV tensors are stored in fixed-size token blocks
(e.g., 16 tokens per block). Because self-attention is causal, block i's KV tensors depend on
EVERY preceding token 0..(i*B - 1), NOT just the tokens inside block i. Therefore, block keys
MUST be chained hashes:

    h_0 = SHA256(SHA256(namespace || lora_id) || block_tokens[0])
    h_i = SHA256(h_{i-1} || block_tokens[i])

If even one token differs in block 0, every downstream block hash diverges automatically.

The seed (`namespace`) must identify everything that changes the *values* of the KV tensors
for identical tokens: model weights (name + revision) and the LoRA adapter. Otherwise a v1
pod and a v2 pod would publish identical block keys for different tensors and the index (or
a KV transfer) could hand v1 KV to a v2 pod. `kv_namespace()` builds that seed; every pod
hashes with its own namespace and the EPP hashes per candidate pod's namespace.
(vLLM itself seeds with a per-process `NONE_HASH` and adds LoRA / multimodal / cache-salt
"extra keys"; llm-d's indexer keys entries by model name. Same idea, different encoding.)
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np

DEFAULT_BLOCK_SIZE = 16

_TOKEN_PATTERN = re.compile(r"\s+|[^\w\s]|[A-Za-z]{1,6}|[0-9]{1,3}|.")


class TokenizerProtocol(Protocol):
    def encode(self, text: str) -> list[int]: ...


class Tokenizer:
    """Fast, deterministic, zero-download subword-style tokenizer with optional HF/MLX wrapper.

    When running with `--backend mlx`, the MLX engine can pass its real HuggingFace/Qwen
    tokenizer. In `--backend sim` and unit tests, this deterministic byte-piece tokenizer
    gives realistic ~3.5-4.5 chars/token ratios and exact reproducibility across EPP & workers.
    """

    _piece_ids: dict[str, int] = {}  # memo of a pure function, shared by all instances

    def __init__(self, backend_tokenizer: TokenizerProtocol | None = None) -> None:
        self._backend = backend_tokenizer

    @classmethod
    def _piece_id(cls, piece: str) -> int:
        tid = cls._piece_ids.get(piece)
        if tid is None:
            # Stable 32-bit token ID per piece so EPP and all workers compute identical IDs
            tid = int.from_bytes(hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest(), "big")
            if len(cls._piece_ids) < 500_000:
                cls._piece_ids[piece] = tid
        return tid

    def encode(self, text: str) -> list[int]:
        if self._backend is not None:
            return list(self._backend.encode(text))
        if not text:
            return []
        return [self._piece_id(p) for p in _TOKEN_PATTERN.findall(text)]


_DEFAULT_TOKENIZER = Tokenizer()


def kv_namespace(model_name: str, model_revision: str = "", lora_id: str = "") -> str:
    """Hash seed identifying the KV tensor *values*: model weights + revision (+ LoRA)."""
    base = f"{model_name}@{model_revision}" if model_revision else model_name
    return f"{base}:{lora_id}" if lora_id else base


def estimate_tokens(text: str, tokenizer: Tokenizer | None = None) -> int:
    tok = tokenizer or _DEFAULT_TOKENIZER
    return len(tok.encode(text))


class ChainedBlockHasher:
    """Incremental chained block hasher: `extend()` hashes only newly completed blocks."""

    def __init__(
        self, *, block_size: int = DEFAULT_BLOCK_SIZE, namespace: str = "default", lora_id: str = ""
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self._parent = hashlib.sha256(f"{namespace}:{lora_id}".encode()).digest()
        self.hashes: list[str] = []

    def extend(self, token_ids: Sequence[int]) -> list[str]:
        b = self.block_size
        while (len(self.hashes) + 1) * b <= len(token_ids):
            start = len(self.hashes) * b
            hasher = hashlib.sha256()
            hasher.update(self._parent)
            # 8-byte big-endian per token (same bytes as int.to_bytes(8, "big")), vectorised.
            hasher.update(np.asarray(token_ids[start : start + b], dtype=">u8").tobytes())
            self._parent = hasher.digest()
            self.hashes.append(self._parent.hex()[:24])
        return self.hashes


def compute_chained_block_hashes(
    token_ids: Sequence[int],
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    namespace: str = "default",
    lora_id: str = "",
) -> list[str]:
    """Compute chained SHA-256 block hashes for full blocks of `block_size` tokens.

    Partial trailing blocks (< block_size tokens) are excluded from prefix caching,
    matching vLLM's Automatic Prefix Caching (APC) behavior.
    """
    hasher = ChainedBlockHasher(block_size=block_size, namespace=namespace, lora_id=lora_id)
    return list(hasher.extend(token_ids))


def approx_prefix_chunks(
    text: str,
    *,
    chunk_chars: int = 64,
) -> list[str]:
    """Approximate character-based chained prefix hashes (Milestone 3 baseline).

    Why it's approximate:
    - Does not use the model's exact tokenizer, so character boundaries misalign with token
      block boundaries (e.g., unicode, formatting whitespace, chat template tokens).
    - Used intentionally to contrast against `compute_chained_block_hashes` + ZMQ KVEvents.
    """
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be positive")
    num_chunks = len(text) // chunk_chars
    if num_chunks == 0:
        return []
    hashes: list[str] = []
    parent = b"approx"
    for idx in range(num_chunks):
        chunk = text[idx * chunk_chars : (idx + 1) * chunk_chars].encode("utf-8")
        parent = hashlib.sha256(parent + chunk).digest()
        hashes.append(parent.hex()[:24])
    return hashes
