"""Milestone 3: Approximate vs. Precise ZMQ KV-Cache Indexers, Speculative Indexing & P2P Sharing.

First principles:
1. Approximate Prefix Indexer (baseline):
   - Chunks prompts by character count (no exact tokenizer) and guesses each pod's LRU cache
     solely from requests *this* EPP routed.
   - Breaks down under two real-world conditions:
     (a) Real GPU KV evictions: the worker drops old blocks under memory pressure, but the
         approximate indexer still thinks they're cached (ghost hits!).
     (b) Multi-EPP HA deployments: EPP-B routes a prompt to Pod 2, but EPP-A has no idea
         Pod 2 now caches that prefix!
2. Precise KV-Cache Indexer (`llm-d` architecture):
   - Exact tokenization + chained SHA-256 block hashes matching the worker's paged KV manager.
   - Real ZeroMQ SUB connected via Pod Discovery to EVERY worker's ZMQ PUB socket, ingesting
     `BlockStored`, `BlockRemoved`, and `AllBlocksCleared` across GPU (`1.0`) and CPU (`0.8`)
     tiers — so *every* EPP replica has an identical, exact real-time view!
   - Speculative Indexing (2.0s TTL): immediately marks blocks as speculatively resident on
     the chosen pod upon routing, preventing concurrent identical prompts from stampeding
     multiple cold pods before the first prefill completes and publishes `BlockStored`.
   - CPU-to-CPU P2P Spillover: when the highest-cache pod is saturated, EPP routes to a cool
     pod and tells it which peer holds the missing blocks in CPU/GPU so it can pull them P2P!
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field

from llmd_lite.protocol.hashing import (
    DEFAULT_BLOCK_SIZE,
    Tokenizer,
    approx_prefix_chunks,
    compute_chained_block_hashes,
)
from llmd_lite.protocol.types import KVEvent, KVEventType, PodSpec, StorageTier
from llmd_lite.workers.kv_events import ZmqKVEventSubscriber

TIER_WEIGHTS: dict[StorageTier, float] = {
    StorageTier.GPU: 1.0,
    StorageTier.CPU: 0.8,
    StorageTier.DISK: 0.4,
}


@dataclass
class PrefixMatch:
    pod_id: str
    matched_blocks: int
    total_blocks: int
    weighted_score: float  # 0..1 accounting for GPU (1.0) vs CPU (0.8) vs Speculative
    gpu_matched: int = 0
    cpu_matched: int = 0
    speculative_matched: int = 0
    missing_hashes: list[str] = field(default_factory=list)

    @property
    def hit_ratio(self) -> float:
        return (self.matched_blocks / self.total_blocks) if self.total_blocks > 0 else 0.0


class KVIndexBase(ABC):
    @abstractmethod
    def match_prompt(self, pod_id: str, prompt: str) -> PrefixMatch:
        """Estimate/compute contiguous prefix match score for `prompt` on `pod_id`."""

    @abstractmethod
    def record_routed(self, pod_id: str, prompt: str) -> None:
        """Notify indexer when EPP routes a request to `pod_id`."""

    def get_block_hashes(self, prompt: str) -> list[str]:
        return []

    def find_p2p_source(
        self,
        target_pod_id: str,
        prompt: str,
        pod_urls: dict[str, str],
    ) -> tuple[str | None, str | None, list[str]]:
        return None, None, []


class ApproximatePrefixIndexer(KVIndexBase):
    """Character-heuristic LRU prefix estimator (Milestone 3 baseline).

    Maintains a per-pod approximate LRU without listening to real worker eviction events.
    """

    def __init__(self, *, chunk_chars: int = 64, estimated_capacity_chunks: int = 128) -> None:
        self.chunk_chars = chunk_chars
        self.estimated_capacity_chunks = max(1, estimated_capacity_chunks)
        self._pod_lru: dict[str, OrderedDict[str, float]] = {}

    def match_prompt(self, pod_id: str, prompt: str) -> PrefixMatch:
        chunks = approx_prefix_chunks(prompt, chunk_chars=self.chunk_chars)
        if not chunks:
            return PrefixMatch(pod_id=pod_id, matched_blocks=0, total_blocks=0, weighted_score=0.0)
        lru = self._pod_lru.get(pod_id)
        if not lru:
            return PrefixMatch(
                pod_id=pod_id,
                matched_blocks=0,
                total_blocks=len(chunks),
                weighted_score=0.0,
                missing_hashes=chunks,
            )
        matched = 0
        for h in chunks:
            if h in lru:
                matched += 1
            else:
                break
        ratio = matched / len(chunks)
        return PrefixMatch(
            pod_id=pod_id,
            matched_blocks=matched,
            total_blocks=len(chunks),
            weighted_score=ratio,
            gpu_matched=matched,
            missing_hashes=chunks[matched:],
        )

    def record_routed(self, pod_id: str, prompt: str) -> None:
        chunks = approx_prefix_chunks(prompt, chunk_chars=self.chunk_chars)
        if not chunks:
            return
        lru = self._pod_lru.setdefault(pod_id, OrderedDict())
        now = time.time()
        for h in chunks:
            if h in lru:
                lru.move_to_end(h)
            else:
                lru[h] = now
            while len(lru) > self.estimated_capacity_chunks:
                lru.popitem(last=False)


class PreciseKVIndexer(KVIndexBase):
    """Exact token-hashed, ZMQ event-driven, tiered (GPU/CPU), speculative KV-Cache Indexer."""

    def __init__(
        self,
        *,
        block_size: int = DEFAULT_BLOCK_SIZE,
        speculative_ttl_s: float = 2.0,
        speculative_weight: float = 0.9,
        tokenizer: Tokenizer | None = None,
        enable_zmq: bool = True,
    ) -> None:
        self.block_size = block_size
        self.speculative_ttl_s = speculative_ttl_s
        self.speculative_weight = speculative_weight
        self.tokenizer = tokenizer or Tokenizer()

        # pod_id -> tier -> set[block_hash]
        self._resident: dict[str, dict[StorageTier, set[str]]] = {}
        # pod_id -> {block_hash: expiry_ts}
        self._speculative: dict[str, dict[str, float]] = {}
        # reverse index: block_hash -> set[(pod_id, StorageTier)] for fast P2P peer lookup
        self._block_locations: dict[str, set[tuple[str, StorageTier]]] = {}

        self.events_applied = 0
        self._subscriber: ZmqKVEventSubscriber | None = (
            ZmqKVEventSubscriber(self.apply_event) if enable_zmq else None
        )

    def start(self) -> None:
        if self._subscriber is not None:
            self._subscriber.start()

    async def stop(self) -> None:
        if self._subscriber is not None:
            await self._subscriber.stop()

    def discover_pod(self, spec: PodSpec) -> None:
        """Pod Discovery hook: connect ZMQ SUB to a newly discovered worker's PUB socket."""
        if self._subscriber is not None and spec.zmq_pub_endpoint:
            self._subscriber.connect(spec.zmq_pub_endpoint)

    def forget_pod(self, spec: PodSpec) -> None:
        if self._subscriber is not None and spec.zmq_pub_endpoint:
            self._subscriber.disconnect(spec.zmq_pub_endpoint)
        self._clear_pod(spec.pod_id)

    def _clear_pod(self, pod_id: str, tier: StorageTier | None = None) -> None:
        tiers = [tier] if tier is not None else list(StorageTier)
        pod_map = self._resident.get(pod_id, {})
        for t in tiers:
            removed = pod_map.pop(t, set())
            for h in removed:
                locs = self._block_locations.get(h)
                if locs is not None:
                    locs.discard((pod_id, t))
                    if not locs:
                        del self._block_locations[h]
        if tier is None:
            self._speculative.pop(pod_id, None)

    def apply_event(self, event: KVEvent) -> None:
        """Apply a real worker KVEvent (`BlockStored`, `BlockRemoved`, `AllBlocksCleared`)."""
        self.events_applied += 1
        pod_id = event.pod_id
        tier = event.tier
        pod_map = self._resident.setdefault(pod_id, {})

        if event.event_type == KVEventType.ALL_BLOCKS_CLEARED:
            self._clear_pod(pod_id, tier)
            return

        tier_set = pod_map.setdefault(tier, set())
        spec_map = self._speculative.get(pod_id)

        if event.event_type == KVEventType.BLOCK_STORED:
            for h in event.block_hashes:
                tier_set.add(h)
                self._block_locations.setdefault(h, set()).add((pod_id, tier))
                # Confirmed storage supersedes speculative entry
                if spec_map is not None:
                    spec_map.pop(h, None)
        elif event.event_type == KVEventType.BLOCK_REMOVED:
            for h in event.block_hashes:
                tier_set.discard(h)
                locs = self._block_locations.get(h)
                if locs is not None:
                    locs.discard((pod_id, tier))
                    if not locs:
                        del self._block_locations[h]

    def _prune_speculative(self, pod_id: str, now: float) -> dict[str, float]:
        spec_map = self._speculative.get(pod_id)
        if not spec_map:
            return {}
        expired = [h for h, exp in spec_map.items() if exp <= now]
        for h in expired:
            del spec_map[h]
        return spec_map

    def get_block_hashes(self, prompt: str) -> list[str]:
        tokens = self.tokenizer.encode(prompt)
        return compute_chained_block_hashes(tokens, block_size=self.block_size)

    def record_routed(self, pod_id: str, prompt: str) -> None:
        """Insert Speculative Index entries with 2.0s TTL immediately on route decision."""
        block_hashes = self.get_block_hashes(prompt)
        if not block_hashes:
            return
        expiry = time.time() + self.speculative_ttl_s
        spec_map = self._speculative.setdefault(pod_id, {})
        gpu_set = self._resident.get(pod_id, {}).get(StorageTier.GPU, set())
        for h in block_hashes:
            if h not in gpu_set:
                spec_map[h] = expiry

    def match_prompt(self, pod_id: str, prompt: str) -> PrefixMatch:
        block_hashes = self.get_block_hashes(prompt)
        if not block_hashes:
            return PrefixMatch(pod_id=pod_id, matched_blocks=0, total_blocks=0, weighted_score=0.0)

        pod_tiers = self._resident.get(pod_id, {})
        gpu_set = pod_tiers.get(StorageTier.GPU, set())
        cpu_set = pod_tiers.get(StorageTier.CPU, set())
        disk_set = pod_tiers.get(StorageTier.DISK, set())
        spec_map = self._prune_speculative(pod_id, time.time())

        weighted_sum = 0.0
        gpu_matched = 0
        cpu_matched = 0
        spec_matched = 0
        matched = 0

        for h in block_hashes:
            if h in gpu_set:
                weighted_sum += TIER_WEIGHTS[StorageTier.GPU]
                gpu_matched += 1
                matched += 1
            elif h in cpu_set:
                weighted_sum += TIER_WEIGHTS[StorageTier.CPU]
                cpu_matched += 1
                matched += 1
            elif h in disk_set:
                weighted_sum += TIER_WEIGHTS[StorageTier.DISK]
                matched += 1
            elif h in spec_map:
                weighted_sum += self.speculative_weight
                spec_matched += 1
                matched += 1
            else:
                break

        return PrefixMatch(
            pod_id=pod_id,
            matched_blocks=matched,
            total_blocks=len(block_hashes),
            weighted_score=weighted_sum / len(block_hashes),
            gpu_matched=gpu_matched,
            cpu_matched=cpu_matched,
            speculative_matched=spec_matched,
            missing_hashes=block_hashes[matched:],
        )

    def find_p2p_source(
        self,
        target_pod_id: str,
        prompt: str,
        pod_urls: dict[str, str],
    ) -> tuple[str | None, str | None, list[str]]:
        """Find the best peer pod holding `target_pod_id`'s missing prefix blocks (CPU or GPU).

        Enables CPU-to-CPU P2P spillover: when Pod A is overloaded/saturated, EPP routes to
        Pod B and gives Pod B Pod A's URL + missing hashes so Pod B pulls KV blocks over the
        network instead of recomputing prefill from scratch!
        """
        target_match = self.match_prompt(target_pod_id, prompt)
        missing = target_match.missing_hashes
        if not missing:
            return None, None, []

        best_peer: str | None = None
        best_blocks: list[str] = []

        for peer_id, peer_url in pod_urls.items():
            if peer_id == target_pod_id or not peer_url:
                continue
            peer_tiers = self._resident.get(peer_id, {})
            peer_gpu = peer_tiers.get(StorageTier.GPU, set())
            peer_cpu = peer_tiers.get(StorageTier.CPU, set())
            contiguous: list[str] = []
            for h in missing:
                if h in peer_cpu or h in peer_gpu:
                    contiguous.append(h)
                else:
                    break
            if len(contiguous) > len(best_blocks):
                best_peer = peer_id
                best_blocks = contiguous

        if best_peer is None or not best_blocks:
            return None, None, []
        return best_peer, pod_urls[best_peer], best_blocks

    def pod_block_counts(self, pod_id: str) -> dict[str, int]:
        pod_tiers = self._resident.get(pod_id, {})
        spec = self._prune_speculative(pod_id, time.time())
        return {
            "gpu": len(pod_tiers.get(StorageTier.GPU, set())),
            "cpu": len(pod_tiers.get(StorageTier.CPU, set())),
            "disk": len(pod_tiers.get(StorageTier.DISK, set())),
            "speculative": len(spec),
        }
