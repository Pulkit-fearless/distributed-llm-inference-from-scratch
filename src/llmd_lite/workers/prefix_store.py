"""Longest-prefix KV-cache store used by the live MLX engine.

The previous MLX engine keyed its cache on `block_hashes[-1]`, i.e. it could only reuse a
cache for an *identical* prompt, while publishing `BlockStored` for every prefix block. The
index then advertised partial-prefix hits the worker could not serve (ghost hits).

This store fixes the contract between what is published and what is servable:
  * An entry holds a model KV cache covering exactly `len(hashes) * block_size` prompt tokens
    (full blocks only) and the chained hashes of those blocks.
  * Because hashes are chained, a request whose block k-1 hash appears in *any* entry shares
    tokens 0..k*B-1 with that entry. `fetch()` finds the largest such k, deep-copies the
    entry's cache and trims it to k*B tokens (caller then feeds only the suffix). So every
    block we publish as stored is genuinely servable, at any prefix length.
  * Per-tier block refcounts (how many entries contain a block) drive events: a block is
    `BlockStored` when its refcount goes 0->1 and `BlockRemoved` when it goes 1->0.
  * An entry whose chain is a strict prefix of a newly inserted chain is dominated and
    dropped (its blocks stay covered, so no events). Entries are LRU-evicted by total cached
    tokens; evicted entries are serialized to disk (the "CPU" tier) and can be promoted back.

Cache objects are opaque; the MLX-specific operations are injected via `CacheOps`, so the
bookkeeping can be tested without Apple Silicon.
"""

from __future__ import annotations

import itertools
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmd_lite.protocol.types import KVEvent, KVEventType, StorageTier
from llmd_lite.workers.kv_events import ZmqKVEventPublisher


@dataclass
class CacheOps:
    copy: Callable[[Any], Any]
    trim_to: Callable[[Any, int], Any]  # trim cache so it covers exactly n tokens
    num_tokens: Callable[[Any], int]
    save: Callable[[Path, Any], None]
    load: Callable[[Path], Any]


@dataclass
class _Entry:
    hashes: list[str]
    cache: Any = None  # GPU tier
    path: Path | None = None  # CPU/disk tier


class PrefixKVStore:
    def __init__(
        self,
        pod_id: str,
        *,
        block_size: int,
        gpu_capacity_tokens: int,
        cpu_capacity_entries: int,
        offload_dir: Path,
        publisher: ZmqKVEventPublisher,
        ops: CacheOps,
    ) -> None:
        self.pod_id = pod_id
        self.block_size = block_size
        self.gpu_capacity_tokens = max(block_size, gpu_capacity_tokens)
        self.cpu_capacity_entries = max(0, cpu_capacity_entries)
        self.offload_dir = offload_dir
        self.publisher = publisher
        self.ops = ops
        self._ids = itertools.count()
        self.gpu: OrderedDict[int, _Entry] = OrderedDict()
        self.cpu: OrderedDict[int, _Entry] = OrderedDict()
        # tier -> block hash -> set of entry ids containing it
        self._index: dict[StorageTier, dict[str, set[int]]] = {StorageTier.GPU: {}, StorageTier.CPU: {}}
        self.hits = 0
        self.lookups = 0

    # ------------------------------------------------------------------ accounting

    @property
    def gpu_tokens(self) -> int:
        return sum(len(e.hashes) for e in self.gpu.values()) * self.block_size

    def blocks(self, tier: StorageTier) -> list[str]:
        return list(self._index[tier])

    def _publish(self, etype: KVEventType, tier: StorageTier, hashes: list[str]) -> None:
        if hashes:
            self.publisher.publish(KVEvent(event_type=etype, pod_id=self.pod_id, block_hashes=hashes, tier=tier))

    def _add(self, tier: StorageTier, eid: int, hashes: list[str]) -> None:
        idx = self._index[tier]
        new = []
        for h in hashes:
            s = idx.setdefault(h, set())
            if not s:
                new.append(h)
            s.add(eid)
        self._publish(KVEventType.BLOCK_STORED, tier, new)

    def _drop(self, tier: StorageTier, eid: int, hashes: list[str]) -> None:
        idx = self._index[tier]
        gone = []
        for h in hashes:
            s = idx.get(h)
            if s is None:
                continue
            s.discard(eid)
            if not s:
                del idx[h]
                gone.append(h)
        self._publish(KVEventType.BLOCK_REMOVED, tier, gone)

    # ------------------------------------------------------------------ lookup

    def _longest(self, tier: StorageTier, hashes: list[str]) -> tuple[int, int | None]:
        idx = self._index[tier]
        for k in range(len(hashes), 0, -1):
            ids = idx.get(hashes[k - 1])
            if ids:
                return k, next(iter(ids))
        return 0, None

    def fetch(self, hashes: list[str], *, max_blocks: int) -> tuple[Any | None, int]:
        """Return (private trimmed copy of the best cache, cached_tokens) or (None, 0)."""
        self.lookups += 1
        hashes = hashes[: max(0, max_blocks)]
        k_gpu, eid_gpu = self._longest(StorageTier.GPU, hashes)
        k_cpu, eid_cpu = self._longest(StorageTier.CPU, hashes)
        if k_cpu > k_gpu and eid_cpu is not None:
            eid_gpu = self._promote(eid_cpu)
            k_gpu = k_cpu
        if not k_gpu or eid_gpu is None:
            return None, 0
        self.gpu.move_to_end(eid_gpu)
        cache = self.ops.copy(self.gpu[eid_gpu].cache)
        n = k_gpu * self.block_size
        cache = self.ops.trim_to(cache, n)
        self.hits += 1
        return cache, n

    def _promote(self, eid: int) -> int:
        entry = self.cpu.pop(eid)
        self._drop(StorageTier.CPU, eid, entry.hashes)
        assert entry.path is not None
        cache = self.ops.load(entry.path)
        entry.path.unlink(missing_ok=True)
        return self._insert_gpu(entry.hashes, cache)

    # ------------------------------------------------------------------ insert / evict

    def insert(self, hashes: list[str], cache: Any) -> None:
        """Insert a cache covering exactly `len(hashes)` full blocks (caller trimmed it)."""
        if not hashes:
            return
        assert self.ops.num_tokens(cache) == len(hashes) * self.block_size
        k, eid = self._longest(StorageTier.GPU, hashes)
        if k == len(hashes) and eid is not None:
            self.gpu.move_to_end(eid)  # already covered by an equal or longer entry
            return
        self._insert_gpu(hashes, cache)

    def _insert_gpu(self, hashes: list[str], cache: Any) -> int:
        dominated = {
            other
            for h in hashes[:-1]
            for other in self._index[StorageTier.GPU].get(h, ())
            if self.gpu[other].hashes[-1] == h
        }
        # Add first, then drop entries whose chain is a strict prefix of the new one: their
        # blocks stay covered, so no Removed/Stored churn is published for them.
        eid = next(self._ids)
        self._add(StorageTier.GPU, eid, hashes)
        self.gpu[eid] = _Entry(hashes=list(hashes), cache=cache)
        for other in dominated:
            entry = self.gpu.pop(other)
            self._drop(StorageTier.GPU, other, entry.hashes)
        self._evict_to_capacity(keep=eid)
        return eid

    def _evict_to_capacity(self, keep: int | None = None) -> None:
        while self.gpu_tokens > self.gpu_capacity_tokens and len(self.gpu) > 1:
            victim = next(iter(self.gpu))
            if victim == keep:
                self.gpu.move_to_end(victim)
                victim = next(iter(self.gpu))
            self._offload(victim)

    def _offload(self, eid: int) -> None:
        entry = self.gpu.pop(eid)
        self._drop(StorageTier.GPU, eid, entry.hashes)
        if self.cpu_capacity_entries <= 0:
            return
        path = self.offload_dir / f"prefix-{self.pod_id}-{eid}.safetensors"
        self.ops.save(path, entry.cache)
        self.cpu[eid] = _Entry(hashes=entry.hashes, path=path)
        self._add(StorageTier.CPU, eid, entry.hashes)
        while len(self.cpu) > self.cpu_capacity_entries:
            old_id, old = self.cpu.popitem(last=False)
            self._drop(StorageTier.CPU, old_id, old.hashes)
            if old.path is not None:
                old.path.unlink(missing_ok=True)

    def evict_lru(self, count: int) -> list[str]:
        """Offload `count` LRU GPU entries; returns block hashes no longer on GPU."""
        before = set(self._index[StorageTier.GPU])
        for _ in range(min(count, len(self.gpu))):
            self._offload(next(iter(self.gpu)))
        return sorted(before - set(self._index[StorageTier.GPU]))

    def clear(self) -> None:
        for eid, e in list(self.gpu.items()):
            self._drop(StorageTier.GPU, eid, e.hashes)
        for eid, e in list(self.cpu.items()):
            self._drop(StorageTier.CPU, eid, e.hashes)
            if e.path is not None:
                e.path.unlink(missing_ok=True)
        self.gpu.clear()
        self.cpu.clear()
