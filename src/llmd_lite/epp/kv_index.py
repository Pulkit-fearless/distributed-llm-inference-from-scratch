"""Approximate vs. Precise KV-cache indexers, speculative entries, resync, and P2P source lookup.

First principles:
1. Approximate prefix indexer (baseline, like llm-d's default "approximate" producer):
   - Chunks prompts by characters and guesses each pod's cache only from requests *this* EPP
     routed. It cannot see real evictions (ghost hits) nor what another EPP replica routed.
2. Precise KV-cache indexer (llm-d's precise prefix-cache producer + llm-d-kv-cache index):
   - Same tokenizer + chained block hashes as the model server (protocol/prompt.py), fed by the
     workers' `BlockStored` / `BlockRemoved` / `AllBlocksCleared` events over ZMQ, per tier.
   - Delivery is not guaranteed by PUB/SUB, so every pod stream is checked for `(epoch, seq)`
     continuity; a gap, a new epoch (worker restart), a newly discovered pod (EPP restart /
     slow joiner) or a scraped `kv_events_seq` that runs ahead of what we applied (lost tail)
     triggers a resync of that pod from its `/kv/snapshot` endpoint. Events that arrive during
     the resync are buffered and replayed if newer than the snapshot.
   - Speculative entries (short TTL) mark blocks as "about to be cached" on the pod we just
     routed to, so a burst of identical prompts doesn't stampede several cold pods before the
     first prefill publishes `BlockStored`. These are per-EPP-replica state (like upstream).
   - P2P source lookup: when the scheduled pod misses a prefix that a *compatible* peer (same
     KV namespace = model + revision) holds in its CPU tier, name that peer so the scheduled
     pod pulls instead of recomputing (llm-d's experimental p2p-source-producer; here the pull
     is a simulated HTTP transfer, see workers/sim_engine.py).
"""

from __future__ import annotations

import asyncio
import contextlib
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from llmd_lite import clock
from llmd_lite.protocol.hashing import approx_prefix_chunks
from llmd_lite.protocol.prompt import PreparedPrompt
from llmd_lite.protocol.types import KVEvent, KVEventType, KVSnapshot, PodSpec, StorageTier
from llmd_lite.workers.kv_events import ZmqKVEventSubscriber

TIER_WEIGHTS: dict[StorageTier, float] = {
    StorageTier.GPU: 1.0,
    StorageTier.CPU: 0.8,
    StorageTier.DISK: 0.4,
}

SnapshotFetcher = Callable[[PodSpec], Awaitable[KVSnapshot | None]]


@dataclass
class PrefixMatch:
    pod_id: str
    matched_blocks: int
    total_blocks: int
    weighted_score: float  # 0..1 accounting for GPU (1.0) vs CPU (0.8) vs speculative
    gpu_matched: int = 0
    cpu_matched: int = 0
    speculative_matched: int = 0
    missing_hashes: list[str] = field(default_factory=list)

    @property
    def hit_ratio(self) -> float:
        return (self.matched_blocks / self.total_blocks) if self.total_blocks > 0 else 0.0


class KVIndexBase(ABC):
    @abstractmethod
    def match(self, pod_id: str, prompt: PreparedPrompt, namespace: str) -> PrefixMatch:
        """Contiguous prefix match of `prompt` (hashed in `namespace`) on `pod_id`."""

    @abstractmethod
    def record_routed(self, pod_id: str, prompt: PreparedPrompt, namespace: str) -> None:
        """Notify the indexer that this EPP routed `prompt` to `pod_id`."""

    def find_p2p_source(
        self,
        target_pod_id: str,
        prompt: PreparedPrompt,
        namespace: str,
        candidates: dict[str, str],
    ) -> tuple[str | None, str | None, list[str]]:
        return None, None, []

    def discover_pod(self, spec: PodSpec) -> None:
        return None

    def forget_pod(self, spec: PodSpec) -> None:
        return None

    def apply_event(self, event: KVEvent) -> None:
        """Worker KV events; the approximate index ignores them by design."""
        return None

    def observe_scraped_seq(self, pod_id: str, seq: int) -> None:
        return None

    def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None


class ApproximatePrefixIndexer(KVIndexBase):
    """Character-chunk LRU prefix estimator built only from this EPP's own routing history."""

    def __init__(self, *, chunk_chars: int = 64, estimated_capacity_chunks: int = 128) -> None:
        self.chunk_chars = chunk_chars
        self.estimated_capacity_chunks = max(1, estimated_capacity_chunks)
        self._pod_lru: dict[str, OrderedDict[str, float]] = {}

    def _chunks(self, prompt: PreparedPrompt, namespace: str) -> list[str]:
        return approx_prefix_chunks(f"{namespace}\x00{prompt.text}", chunk_chars=self.chunk_chars)

    def match(self, pod_id: str, prompt: PreparedPrompt, namespace: str) -> PrefixMatch:
        chunks = self._chunks(prompt, namespace)
        if not chunks:
            return PrefixMatch(pod_id=pod_id, matched_blocks=0, total_blocks=0, weighted_score=0.0)
        lru = self._pod_lru.get(pod_id, OrderedDict())
        matched = 0
        for h in chunks:
            if h not in lru:
                break
            matched += 1
        ratio = matched / len(chunks)
        return PrefixMatch(
            pod_id=pod_id,
            matched_blocks=matched,
            total_blocks=len(chunks),
            weighted_score=ratio,
            gpu_matched=matched,
            missing_hashes=chunks[matched:],
        )

    def record_routed(self, pod_id: str, prompt: PreparedPrompt, namespace: str) -> None:
        chunks = self._chunks(prompt, namespace)
        lru = self._pod_lru.setdefault(pod_id, OrderedDict())
        ts = clock.now()
        for h in chunks:
            if h in lru:
                lru.move_to_end(h)
            else:
                lru[h] = ts
            while len(lru) > self.estimated_capacity_chunks:
                lru.popitem(last=False)


@dataclass
class _PodStream:
    """Event-stream bookkeeping for one pod."""

    spec: PodSpec | None = None
    epoch: str | None = None
    last_seq: int = 0
    resyncing: bool = False
    buffer: list[KVEvent] = field(default_factory=list)
    behind_since: float | None = None
    retry_after: float = 0.0


class PreciseKVIndexer(KVIndexBase):
    """Exact token-hashed, event-driven, tiered (GPU/CPU), speculative KV-cache index."""

    def __init__(
        self,
        *,
        speculative_ttl_s: float = 2.0,
        speculative_weight: float = 0.9,
        enable_zmq: bool = True,
        snapshot_fetcher: SnapshotFetcher | None = None,
        tail_grace_s: float = 0.5,
        resync_backoff_s: float = 1.0,
        min_cached_token_delta: int = 64,
    ) -> None:
        self.resync_backoff_s = resync_backoff_s
        self.speculative_ttl_s = speculative_ttl_s
        self.speculative_weight = speculative_weight
        self.snapshot_fetcher = snapshot_fetcher
        self.tail_grace_s = tail_grace_s
        self.min_cached_token_delta = min_cached_token_delta

        # pod_id -> tier -> set[block_hash]
        self._resident: dict[str, dict[StorageTier, set[str]]] = {}
        # pod_id -> {block_hash: expiry_ts}
        self._speculative: dict[str, dict[str, float]] = {}
        self._streams: dict[str, _PodStream] = {}
        self._resync_tasks: set[asyncio.Task[None]] = set()

        self.events_applied = 0
        self.gaps_detected = 0
        self.resyncs_completed = 0
        self._subscriber: ZmqKVEventSubscriber | None = (
            ZmqKVEventSubscriber(self.apply_event) if enable_zmq else None
        )

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        if self._subscriber is not None:
            self._subscriber.start()

    async def stop(self) -> None:
        if self._subscriber is not None:
            await self._subscriber.stop()
        for t in list(self._resync_tasks):
            t.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t

    def discover_pod(self, spec: PodSpec) -> None:
        """Pod discovery: subscribe to the pod's PUB socket, then snapshot it (slow-joiner safe)."""
        st = self._streams.setdefault(spec.pod_id, _PodStream())
        st.spec = spec
        if self._subscriber is not None and spec.zmq_pub_endpoint:
            self._subscriber.connect(spec.zmq_pub_endpoint)
        self._request_resync(spec.pod_id)

    def forget_pod(self, spec: PodSpec) -> None:
        if self._subscriber is not None and spec.zmq_pub_endpoint:
            self._subscriber.disconnect(spec.zmq_pub_endpoint)
        self._clear_pod(spec.pod_id)
        self._speculative.pop(spec.pod_id, None)
        self._streams.pop(spec.pod_id, None)

    # ------------------------------------------------------------------ event application

    def _clear_pod(self, pod_id: str, tier: StorageTier | None = None) -> None:
        pod_map = self._resident.get(pod_id)
        if pod_map is None:
            return
        if tier is None:
            pod_map.clear()
        else:
            pod_map.pop(tier, None)

    def _apply(self, event: KVEvent) -> None:
        self.events_applied += 1
        pod_map = self._resident.setdefault(event.pod_id, {})
        if event.event_type == KVEventType.ALL_BLOCKS_CLEARED:
            self._clear_pod(event.pod_id, event.tier)
            return
        tier_set = pod_map.setdefault(event.tier, set())
        if event.event_type == KVEventType.BLOCK_STORED:
            tier_set.update(event.block_hashes)
            spec_map = self._speculative.get(event.pod_id)
            if spec_map:
                for h in event.block_hashes:
                    spec_map.pop(h, None)
        elif event.event_type == KVEventType.BLOCK_REMOVED:
            tier_set.difference_update(event.block_hashes)

    def apply_event(self, event: KVEvent) -> None:
        """Apply a worker KV event, enforcing per-pod (epoch, seq) continuity."""
        if event.seq <= 0:  # unsequenced (hand-injected) event: apply as-is
            self._apply(event)
            return
        st = self._streams.setdefault(event.pod_id, _PodStream())
        if st.resyncing:
            st.buffer.append(event)
            return
        if st.epoch == event.epoch:
            if event.seq <= st.last_seq:
                return  # duplicate / already covered by a snapshot
            if event.seq == st.last_seq + 1:
                self._apply(event)
                st.last_seq = event.seq
                return
        # Gap, new epoch (worker restart), or first event from a never-synced pod.
        if st.epoch is not None or st.last_seq > 0:
            self.gaps_detected += 1
        if not self._can_resync(st):
            # No way to resync: best effort, adopt the stream from here.
            self._apply(event)
            st.epoch, st.last_seq = event.epoch, event.seq
            return
        st.buffer.append(event)
        self._request_resync(event.pod_id)

    def observe_scraped_seq(self, pod_id: str, seq: int) -> None:
        """Tail-loss detector: the pod's /metrics says it published more than we applied."""
        st = self._streams.get(pod_id)
        if st is None or st.resyncing or not self._can_resync(st):
            return
        now = clock.now()
        if seq < st.last_seq:  # worker restarted and we haven't seen its new epoch yet
            self._request_resync(pod_id)
        elif seq > st.last_seq:
            if st.behind_since is None:
                st.behind_since = now
            elif now - st.behind_since >= self.tail_grace_s:
                self._request_resync(pod_id)
        else:
            st.behind_since = None

    def _can_resync(self, st: _PodStream) -> bool:
        return (
            self.snapshot_fetcher is not None
            and st.spec is not None
            and clock.now() >= st.retry_after
        )

    def _request_resync(self, pod_id: str) -> None:
        st = self._streams.get(pod_id)
        if st is None or st.resyncing or not self._can_resync(st):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # no loop yet; the next event / scrape will retry
        st.resyncing = True
        task = loop.create_task(self.resync_pod(pod_id))
        self._resync_tasks.add(task)
        task.add_done_callback(self._resync_tasks.discard)

    async def resync_pod(self, pod_id: str) -> bool:
        """Replace a pod's index state with its snapshot, then replay newer buffered events."""
        st = self._streams.get(pod_id)
        if st is None or st.spec is None or self.snapshot_fetcher is None:
            return False
        st.resyncing = True
        try:
            snap = await self.snapshot_fetcher(st.spec)
        except Exception:
            snap = None
        if snap is None:
            # Snapshot endpoint unreachable: fall back to best effort (apply what we buffered,
            # adopt the stream) and retry later via the tail check, instead of wedging.
            st.resyncing = False
            st.behind_since = None
            st.retry_after = clock.now() + self.resync_backoff_s
            for ev in sorted(st.buffer, key=lambda e: e.seq):
                self._apply(ev)
                st.epoch, st.last_seq = ev.epoch, ev.seq
            st.buffer = []
            return False
        pod_map = self._resident.setdefault(pod_id, {})
        pod_map.clear()
        pod_map[StorageTier.GPU] = set(snap.gpu_blocks)
        pod_map[StorageTier.CPU] = set(snap.cpu_blocks)
        st.epoch, st.last_seq = snap.epoch, snap.seq
        st.behind_since = None
        buffered = sorted(st.buffer, key=lambda e: e.seq)
        st.buffer = []
        st.resyncing = False
        self.resyncs_completed += 1
        for ev in buffered:
            if ev.epoch == snap.epoch and ev.seq <= snap.seq:
                continue
            self.apply_event(ev)  # may detect another gap and resync again
        return True

    def stream_state(self, pod_id: str) -> tuple[str | None, int]:
        st = self._streams.get(pod_id)
        return (st.epoch, st.last_seq) if st else (None, 0)

    # ------------------------------------------------------------------ queries

    def _prune_speculative(self, pod_id: str, now: float) -> dict[str, float]:
        spec_map = self._speculative.get(pod_id)
        if not spec_map:
            return {}
        for h in [h for h, exp in spec_map.items() if exp <= now]:
            del spec_map[h]
        return spec_map

    def record_routed(self, pod_id: str, prompt: PreparedPrompt, namespace: str) -> None:
        """Insert speculative entries (short TTL) for blocks the pod is about to compute."""
        block_hashes = prompt.block_hashes(namespace)
        if not block_hashes:
            return
        expiry = clock.now() + self.speculative_ttl_s
        spec_map = self._speculative.setdefault(pod_id, {})
        gpu_set = self._resident.get(pod_id, {}).get(StorageTier.GPU, set())
        for h in block_hashes:
            if h not in gpu_set:
                spec_map[h] = expiry

    def match(self, pod_id: str, prompt: PreparedPrompt, namespace: str) -> PrefixMatch:
        block_hashes = prompt.block_hashes(namespace)
        if not block_hashes:
            return PrefixMatch(pod_id=pod_id, matched_blocks=0, total_blocks=0, weighted_score=0.0)
        pod_tiers = self._resident.get(pod_id, {})
        gpu_set = pod_tiers.get(StorageTier.GPU, set())
        cpu_set = pod_tiers.get(StorageTier.CPU, set())
        disk_set = pod_tiers.get(StorageTier.DISK, set())
        spec_map = self._prune_speculative(pod_id, clock.now())

        weighted_sum = 0.0
        gpu_matched = cpu_matched = spec_matched = matched = 0
        for h in block_hashes:
            if h in gpu_set:
                weighted_sum += TIER_WEIGHTS[StorageTier.GPU]
                gpu_matched += 1
            elif h in cpu_set:
                weighted_sum += TIER_WEIGHTS[StorageTier.CPU]
                cpu_matched += 1
            elif h in disk_set:
                weighted_sum += TIER_WEIGHTS[StorageTier.DISK]
            elif h in spec_map:
                weighted_sum += self.speculative_weight
                spec_matched += 1
            else:
                break
            matched += 1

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
        prompt: PreparedPrompt,
        namespace: str,
        candidates: dict[str, str],
    ) -> tuple[str | None, str | None, list[str]]:
        """Best compatible peer holding the target's missing prefix blocks in its CPU tier.

        `candidates` must already be restricted to healthy pods of the same KV namespace
        (model + revision); hashes are namespace-seeded, so an incompatible peer could not
        match anyway, but we never even consider it. Only CPU-tier blocks qualify (the
        source's GPU is never touched, as in llm-d's P2P design), and the pull is only worth
        it if the peer is ahead by at least `min_cached_token_delta` tokens.
        """
        target = self.match(target_pod_id, prompt, namespace)
        missing = [h for h in target.missing_hashes]
        # Speculative blocks are not real; treat them as missing for P2P purposes.
        if target.speculative_matched:
            confirmed = target.matched_blocks - target.speculative_matched
            missing = prompt.block_hashes(namespace)[confirmed:]
        if not missing:
            return None, None, []
        best_peer: str | None = None
        best_blocks: list[str] = []
        for peer_id, peer_url in candidates.items():
            if peer_id == target_pod_id or not peer_url:
                continue
            peer_cpu = self._resident.get(peer_id, {}).get(StorageTier.CPU, set())
            contiguous: list[str] = []
            for h in missing:
                if h not in peer_cpu:
                    break
                contiguous.append(h)
            if len(contiguous) > len(best_blocks):
                best_peer, best_blocks = peer_id, contiguous
        if best_peer is None or len(best_blocks) * prompt.block_size < self.min_cached_token_delta:
            return None, None, []
        return best_peer, candidates[best_peer], best_blocks

    def pod_block_counts(self, pod_id: str) -> dict[str, int]:
        pod_tiers = self._resident.get(pod_id, {})
        spec = self._prune_speculative(pod_id, clock.now())
        return {
            "gpu": len(pod_tiers.get(StorageTier.GPU, set())),
            "cpu": len(pod_tiers.get(StorageTier.CPU, set())),
            "disk": len(pod_tiers.get(StorageTier.DISK, set())),
            "speculative": len(spec),
        }

    def resident_blocks(self, pod_id: str, tier: StorageTier) -> set[str]:
        return set(self._resident.get(pod_id, {}).get(tier, set()))
