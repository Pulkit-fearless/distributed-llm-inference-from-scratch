"""Exact deterministic tokenization and chained KV-cache block hashing.

First principles:
In paged attention (vLLM / SGLang / llm-d), KV tensors are stored in fixed-size token blocks
(e.g., 16 tokens per block). Because self-attention is causal, block i's KV tensors depend on
EVERY preceding token 0..(i*B - 1), NOT just the tokens inside block i. Therefore, block keys
MUST be chained hashes:

    h_0 = SHA256(namespace || lora_id || block_tokens[0])
    h_i = SHA256(h_{i-1} || block_tokens[i])

If even one token differs in block 0, every downstream block hash diverges automatically.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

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

    def __init__(self, backend_tokenizer: TokenizerProtocol | None = None) -> None:
        self._backend = backend_tokenizer

    def encode(self, text: str) -> list[int]:
        if self._backend is not None:
            return list(self._backend.encode(text))
        if not text:
            return []
        pieces = _TOKEN_PATTERN.findall(text)
        # Stable 32-bit token ID per piece so EPP and all workers compute identical IDs
        return [
            int.from_bytes(hashlib.blake2b(p.encode("utf-8"), digest_size=4).digest(), "big")
            for p in pieces
        ]


_DEFAULT_TOKENIZER = Tokenizer()


def estimate_tokens(text: str, tokenizer: Tokenizer | None = None) -> int:
    tok = tokenizer or _DEFAULT_TOKENIZER
    return len(tok.encode(text))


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
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    num_full_blocks = len(token_ids) // block_size
    if num_full_blocks == 0:
        return []

    hashes: list[str] = []
    parent_digest = hashlib.sha256(f"{namespace}:{lora_id}".encode()).digest()

    for block_idx in range(num_full_blocks):
        start = block_idx * block_size
        block_slice = token_ids[start : start + block_size]
        hasher = hashlib.sha256()
        hasher.update(parent_digest)
        for tid in block_slice:
            hasher.update(int(tid).to_bytes(8, "big", signed=False))
        parent_digest = hasher.digest()
        hashes.append(parent_digest.hex()[:24])

    return hashes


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
