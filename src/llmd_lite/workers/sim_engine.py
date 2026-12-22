"""Calibrated physics-based GPU cluster simulator WorkerEngine (`--backend sim`).

Exposes the exact same OpenAI HTTP API, Prometheus `/metrics`, ZMQ `KVEvents`,
CPU-to-CPU P2P block pull, and P -> D KV transfer contract as the live MLX backend,
while faithfully modeling H100/L40S/A100 physics up to 8-16+ simulated GPUs on a laptop.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from typing import Any

import httpx
import numpy as np

from llmd_lite.protocol.hashing import DEFAULT_BLOCK_SIZE, Tokenizer, compute_chained_block_hashes
from llmd_lite.protocol.types import (
    CompletionRequest,
    KVEvent,
    KVEventType,
    KVTransferParams,
    PodMetrics,
    PodSpec,
    StorageTier,
    WideEpRankState,
)
from llmd_lite.workers.base import KVPullResponse, TokenChunk, WorkerEngine
from llmd_lite.workers.gpu_profiles import (
    compute_decode_tpot_ms,
    compute_kv_transfer_ms,
    compute_prefill_ms,
    get_gpu_profile,
)
from llmd_lite.workers.kv_events import ZmqKVEventPublisher


class TieredBlockCache:
    """Two-tier (GPU HBM -> CPU RAM) LRU KV block manager emitting real KVEvents."""

    def __init__(
        self,
        pod_id: str,
        *,
        gpu_capacity_blocks: int = 128,
        cpu_capacity_blocks: int = 512,
        publisher: ZmqKVEventPublisher | None = None,
    ) -> None:
        self.pod_id = pod_id
        self.gpu_capacity_blocks = max(1, gpu_capacity_blocks)
        self.cpu_capacity_blocks = max(0, cpu_capacity_blocks)
        self._publisher = publisher
        # OrderedDict preserves LRU order: oldest at front, MRU at end
        self.gpu_blocks: OrderedDict[str, float] = OrderedDict()
        self.cpu_blocks: OrderedDict[str, float] = OrderedDict()

    @property
    def gpu_usage(self) -> float:
        return min(1.0, len(self.gpu_blocks) / self.gpu_capacity_blocks)

    @property
    def cpu_usage(self) -> float:
        if self.cpu_capacity_blocks == 0:
            return 0.0
        return min(1.0, len(self.cpu_blocks) / self.cpu_capacity_blocks)

    def match_prefix(self, block_hashes: list[str]) -> tuple[list[str], list[str], list[str]]:
        """Contiguous prefix match from block 0.

        Returns `(gpu_hits, cpu_hits, misses)`. Stops at the first missing block because
        causal attention cannot reuse block k if block k-1 is absent.
        """
        gpu_hits: list[str] = []
        cpu_hits: list[str] = []
        for idx, h in enumerate(block_hashes):
            if h in self.gpu_blocks:
                self.gpu_blocks.move_to_end(h)
                gpu_hits.append(h)
            elif h in self.cpu_blocks:
                self.cpu_blocks.move_to_end(h)
                cpu_hits.append(h)
            else:
                return gpu_hits, cpu_hits, block_hashes[idx:]
        return gpu_hits, cpu_hits, []

    def store_gpu_blocks(self, block_hashes: list[str]) -> list[str]:
        """Insert blocks into GPU tier, offloading evicted LRU blocks to CPU tier."""
        newly_stored_gpu: list[str] = []
        evicted_from_gpu: list[str] = []
        stored_in_cpu: list[str] = []
        evicted_from_cpu: list[str] = []
        now = time.time()

        for h in block_hashes:
            if h in self.gpu_blocks:
                self.gpu_blocks.move_to_end(h)
                continue
            if h in self.cpu_blocks:
                # Promote from CPU -> GPU
                del self.cpu_blocks[h]
            self.gpu_blocks[h] = now
            newly_stored_gpu.append(h)

            while len(self.gpu_blocks) > self.gpu_capacity_blocks:
                victim, _ = self.gpu_blocks.popitem(last=False)
                evicted_from_gpu.append(victim)
                if self.cpu_capacity_blocks > 0:
                    self.cpu_blocks[victim] = now
                    stored_in_cpu.append(victim)
                    while len(self.cpu_blocks) > self.cpu_capacity_blocks:
                        cpu_victim, _ = self.cpu_blocks.popitem(last=False)
                        evicted_from_cpu.append(cpu_victim)

        if self._publisher is not None:
            if evicted_from_gpu:
                self._publisher.publish(
                    KVEvent(
                        event_type=KVEventType.BLOCK_REMOVED,
                        pod_id=self.pod_id,
                        block_hashes=evicted_from_gpu,
                        tier=StorageTier.GPU,
                    )
                )
            if stored_in_cpu:
                self._publisher.publish(
                    KVEvent(
                        event_type=KVEventType.BLOCK_STORED,
                        pod_id=self.pod_id,
                        block_hashes=stored_in_cpu,
                        tier=StorageTier.CPU,
                    )
                )
            if evicted_from_cpu:
                self._publisher.publish(
                    KVEvent(
                        event_type=KVEventType.BLOCK_REMOVED,
                        pod_id=self.pod_id,
                        block_hashes=evicted_from_cpu,
                        tier=StorageTier.CPU,
                    )
                )
            if newly_stored_gpu:
                self._publisher.publish(
                    KVEvent(
                        event_type=KVEventType.BLOCK_STORED,
                        pod_id=self.pod_id,
                        block_hashes=newly_stored_gpu,
                        tier=StorageTier.GPU,
                    )
                )

        return newly_stored_gpu

    def evict_gpu(self, count: int) -> list[str]:
        """Explicitly evict `count` LRU GPU blocks (offloading to CPU tier if configured)."""
        evicted: list[str] = []
        stored_cpu: list[str] = []
        evicted_cpu: list[str] = []
        now = time.time()
        for _ in range(min(count, len(self.gpu_blocks))):
            victim, _ = self.gpu_blocks.popitem(last=False)
            evicted.append(victim)
            if self.cpu_capacity_blocks > 0:
                self.cpu_blocks[victim] = now
                stored_cpu.append(victim)
                while len(self.cpu_blocks) > self.cpu_capacity_blocks:
                    cpu_victim, _ = self.cpu_blocks.popitem(last=False)
                    evicted_cpu.append(cpu_victim)

        if self._publisher is not None:
            if evicted:
                self._publisher.publish(
                    KVEvent(
                        event_type=KVEventType.BLOCK_REMOVED,
                        pod_id=self.pod_id,
                        block_hashes=evicted,
                        tier=StorageTier.GPU,
                    )
                )
            if stored_cpu:
                self._publisher.publish(
                    KVEvent(
                        event_type=KVEventType.BLOCK_STORED,
                        pod_id=self.pod_id,
                        block_hashes=stored_cpu,
                        tier=StorageTier.CPU,
                    )
                )
            if evicted_cpu:
                self._publisher.publish(
                    KVEvent(
                        event_type=KVEventType.BLOCK_REMOVED,
                        pod_id=self.pod_id,
                        block_hashes=evicted_cpu,
                        tier=StorageTier.CPU,
                    )
                )
        return evicted

    def clear(self) -> None:
        self.gpu_blocks.clear()
        self.cpu_blocks.clear()
        if self._publisher is not None:
            self._publisher.publish(
                KVEvent(
                    event_type=KVEventType.ALL_BLOCKS_CLEARED,
                    pod_id=self.pod_id,
                    tier=StorageTier.GPU,
                )
            )
            self._publisher.publish(
                KVEvent(
                    event_type=KVEventType.ALL_BLOCKS_CLEARED,
                    pod_id=self.pod_id,
                    tier=StorageTier.CPU,
                )
            )


class SimWorkerEngine(WorkerEngine):
    """Calibrated physics simulator engine for single-GPU or multi-GPU distributed clusters."""

    def __init__(
        self,
        spec: PodSpec,
        *,
        gpu_capacity_blocks: int = 128,
        cpu_capacity_blocks: int = 512,
        max_concurrent_reqs: int = 16,
        block_size: int = DEFAULT_BLOCK_SIZE,
        time_scale: float = 0.05,
        bind_zmq: bool = True,
        zmq_bind_endpoint: str = "tcp://127.0.0.1:0",
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.spec = spec
        self.profile = get_gpu_profile(spec.gpu_profile)
        self.block_size = block_size
        self.time_scale = max(0.0, time_scale)
        self.max_concurrent_reqs = max(1, max_concurrent_reqs)
        self.tokenizer = tokenizer or Tokenizer()

        self.publisher = ZmqKVEventPublisher(spec.pod_id)
        if bind_zmq:
            actual_ep = self.publisher.bind(zmq_bind_endpoint)
            self.spec.zmq_pub_endpoint = actual_ep

        self.cache = TieredBlockCache(
            spec.pod_id,
            gpu_capacity_blocks=gpu_capacity_blocks,
            cpu_capacity_blocks=cpu_capacity_blocks,
            publisher=self.publisher,
        )

        # Runtime concurrency & latency telemetry
        self._sem = asyncio.Semaphore(self.max_concurrent_reqs)
        self._running_reqs = 0
        self._waiting_reqs = 0
        self._active_prefills = 0
        self._active_prefill_tokens = 0
        self._active_tokens = 0
        self._total_completed = 0
        self._ttft_history: deque[float] = deque(maxlen=200)
        self._tpot_history: deque[float] = deque(maxlen=200)
        self._hit_ratio_history: deque[float] = deque(maxlen=200)

        # P -> D transfer staging buffer
        self._pending_transfers: dict[str, dict[str, Any]] = {}

        # Optional Wide-EP (DP attention + EP experts) rank state
        self._wide_ep_ranks: list[WideEpRankState] = []
        if spec.dp_size > 1 or spec.ep_size > 1:
            num_ranks = max(1, spec.dp_size)
            num_experts = max(8, spec.ep_size * 4)
            per_rank = max(1, num_experts // num_ranks)
            for r in range(num_ranks):
                hot = list(range(r * per_rank, min(num_experts, (r + 1) * per_rank)))
                self._wide_ep_ranks.append(
                    WideEpRankState(dp_rank=r, hot_experts=hot)
                )

    async def _sim_sleep(self, sim_ms: float) -> None:
        if self.time_scale > 0.0 and sim_ms > 0.0:
            await asyncio.sleep((sim_ms / 1000.0) * self.time_scale)

    async def _pull_p2p_blocks(self, source_url: str, block_hashes: list[str]) -> list[str]:
        if not source_url or not block_hashes:
            return []
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.post(
                    f"{source_url.rstrip('/')}/kv/pull",
                    json={
                        "block_hashes": block_hashes,
                        "requesting_pod_id": self.spec.pod_id,
                    },
                )
                if resp.status_code == 200:
                    data = resp.json()
                    return list(data.get("found_blocks", []))
        except Exception:
            return []
        return []

    async def generate_stream(self, req: CompletionRequest) -> AsyncIterator[TokenChunk]:
        token_ids = self.tokenizer.encode(req.prompt)
        prompt_tokens = max(1, len(token_ids))
        block_hashes = compute_chained_block_hashes(token_ids, block_size=self.block_size)

        self._waiting_reqs += 1
        queue_enter = time.perf_counter()
        async with self._sem:
            self._waiting_reqs = max(0, self._waiting_reqs - 1)
            queue_wait_sim_ms = (
                (time.perf_counter() - queue_enter) * 1000.0 / max(self.time_scale, 1e-6)
                if self.time_scale > 0
                else 0.0
            )
            self._running_reqs += 1
            self._active_tokens += prompt_tokens

            # Wide-EP rank tracking
            chosen_rank: WideEpRankState | None = None
            wide_ep_all2all_ms = 0.0
            if self._wide_ep_ranks:
                rank_idx = (
                    req.dp_rank_hint
                    if req.dp_rank_hint is not None
                    and 0 <= req.dp_rank_hint < len(self._wide_ep_ranks)
                    else min(
                        range(len(self._wide_ep_ranks)),
                        key=lambda i: self._wide_ep_ranks[i].active_requests,
                    )
                )
                chosen_rank = self._wide_ep_ranks[rank_idx]
                chosen_rank.active_requests += 1
                chosen_rank.kv_cache_usage = min(1.0, chosen_rank.active_requests / 8.0)
                if req.target_experts:
                    local_hits = sum(
                        1 for e in req.target_experts if e in chosen_rank.hot_experts
                    )
                    remote_frac = 1.0 - (local_hits / len(req.target_experts))
                    # Remote expert dispatch incurs All-to-All NVLink/IB communication + load imbalance
                    wide_ep_all2all_ms = (
                        1.5 + 8.0 * remote_frac + 1.8 * max(0, chosen_rank.active_requests - 1)
                    )

            try:
                # ---- PHASE 2 DECODE (remote prefill already completed on P pod) ----
                if req.do_remote_prefill and req.kv_transfer_params is not None:
                    params = req.kv_transfer_params
                    transfer_ms, kv_bytes = compute_kv_transfer_ms(
                        self.profile,
                        num_tokens=params.num_tokens or prompt_tokens,
                        transport=params.transport,
                    )
                    # Optionally fetch transfer metadata from P if prefill_url is reachable
                    await self._sim_sleep(transfer_ms)
                    if params.block_hashes:
                        self.cache.store_gpu_blocks(params.block_hashes)
                    elif block_hashes:
                        self.cache.store_gpu_blocks(block_hashes)

                    ttft_ms = params.prefill_ttft_ms + transfer_ms + queue_wait_sim_ms
                    self._ttft_history.append(ttft_ms)
                    self._hit_ratio_history.append(1.0)

                    num_out = max(1, req.max_tokens)
                    tpot_samples: list[float] = []
                    for step in range(num_out):
                        tpot_ms = compute_decode_tpot_ms(
                            self.profile,
                            active_batch_size=self._running_reqs,
                            active_kv_tokens=self._active_tokens + step,
                            tp_size=self.spec.tp_size,
                            prefill_interference_tokens=0,  # Pure decode pod: zero prefill stall!
                            wide_ep_all2all_ms=wide_ep_all2all_ms,
                        )
                        tpot_samples.append(tpot_ms)
                        await self._sim_sleep(tpot_ms)
                        self._active_tokens += 1
                        yield TokenChunk(
                            text=f" tok{step}" if step > 0 else (params.first_token or "tok0"),
                            token_index=step,
                            is_first=(step == 0),
                            is_final=(step == num_out - 1),
                            ttft_ms=ttft_ms,
                            tpot_ms=float(np.mean(tpot_samples)),
                            prompt_tokens=prompt_tokens,
                            uncached_prompt_tokens=0,
                            prefix_hit_ratio=1.0,
                            metadata={
                                "mode": "pd_decode",
                                "transfer_ms": round(transfer_ms, 3),
                                "transfer_bytes": kv_bytes,
                                "transport": params.transport,
                                "prefill_pod_id": params.prefill_pod_id,
                            },
                        )
                    self._tpot_history.append(float(np.mean(tpot_samples)))
                    self._total_completed += 1
                    return

                # ---- LOCAL PREFIX LOOKUP + OPTIONAL CPU-TO-CPU P2P PULL ----
                gpu_hits, cpu_hits, misses = self.cache.match_prefix(block_hashes)
                p2p_pulled: list[str] = []
                if misses and req.p2p_source_url and req.p2p_block_hashes:
                    pulled = await self._pull_p2p_blocks(req.p2p_source_url, misses)
                    # Contiguous pulled prefix
                    for expected in misses:
                        if expected in pulled:
                            p2p_pulled.append(expected)
                        else:
                            break
                    if p2p_pulled:
                        misses = misses[len(p2p_pulled) :]

                total_blocks = max(1, len(block_hashes))
                cached_blocks = len(gpu_hits) + len(cpu_hits) + len(p2p_pulled)
                hit_ratio = (cached_blocks / len(block_hashes)) if block_hashes else 0.0
                cached_tokens = cached_blocks * self.block_size
                uncached_tokens = max(1, prompt_tokens - cached_tokens)
                cpu_reloaded_tokens = len(cpu_hits) * self.block_size
                p2p_pulled_tokens = len(p2p_pulled) * self.block_size

                # ---- PREFILL COMPUTE ----
                self._active_prefills += 1
                self._active_prefill_tokens += uncached_tokens
                try:
                    prefill_ms = compute_prefill_ms(
                        self.profile,
                        uncached_tokens=uncached_tokens,
                        cached_tokens=cached_tokens,
                        tp_size=self.spec.tp_size,
                        concurrent_prefills=self._active_prefills,
                        active_decode_reqs=max(0, self._running_reqs - self._active_prefills),
                        p2p_pulled_tokens=p2p_pulled_tokens,
                        cpu_reloaded_tokens=cpu_reloaded_tokens,
                    )
                    await self._sim_sleep(prefill_ms)
                finally:
                    self._active_prefills = max(0, self._active_prefills - 1)
                    self._active_prefill_tokens = max(
                        0, self._active_prefill_tokens - uncached_tokens
                    )

                if block_hashes:
                    self.cache.store_gpu_blocks(block_hashes)

                ttft_ms = prefill_ms + queue_wait_sim_ms
                self._ttft_history.append(ttft_ms)
                self._hit_ratio_history.append(hit_ratio)

                # ---- PHASE 1 PREFILL ONLY (do_remote_decode=True) ----
                if req.do_remote_decode:
                    _, kv_bytes = compute_kv_transfer_ms(
                        self.profile, num_tokens=prompt_tokens, transport=self.spec.transport
                    )
                    transfer_params = KVTransferParams(
                        prefill_pod_id=self.spec.pod_id,
                        prefill_url=self.spec.url,
                        decode_pod_id=(
                            req.kv_transfer_params.decode_pod_id
                            if req.kv_transfer_params
                            else None
                        ),
                        block_hashes=block_hashes,
                        num_tokens=prompt_tokens,
                        kv_size_bytes=kv_bytes,
                        transport=self.spec.transport,
                        prefill_ttft_ms=ttft_ms,
                        first_token="tok0",
                    )
                    self._pending_transfers[transfer_params.transfer_id] = {
                        "transfer_id": transfer_params.transfer_id,
                        "block_hashes": block_hashes,
                        "num_tokens": prompt_tokens,
                        "kv_size_bytes": kv_bytes,
                    }
                    self._total_completed += 1
                    yield TokenChunk(
                        text="tok0",
                        token_index=0,
                        is_first=True,
                        is_final=True,
                        ttft_ms=ttft_ms,
                        tpot_ms=0.0,
                        prompt_tokens=prompt_tokens,
                        uncached_prompt_tokens=uncached_tokens,
                        prefix_hit_ratio=hit_ratio,
                        kv_transfer_params=transfer_params,
                        metadata={"mode": "pd_prefill", "p2p_pulled_blocks": len(p2p_pulled)},
                    )
                    return

                # ---- MONOLITHIC DECODE LOOP ----
                num_out = max(1, req.max_tokens)
                tpot_samples = []
                for step in range(num_out):
                    tpot_ms = compute_decode_tpot_ms(
                        self.profile,
                        active_batch_size=self._running_reqs,
                        active_kv_tokens=self._active_tokens + step,
                        tp_size=self.spec.tp_size,
                        prefill_interference_tokens=self._active_prefill_tokens,
                        wide_ep_all2all_ms=wide_ep_all2all_ms,
                    )
                    tpot_samples.append(tpot_ms)
                    if step > 0:
                        await self._sim_sleep(tpot_ms)
                    self._active_tokens += 1
                    yield TokenChunk(
                        text=f" tok{step}" if step > 0 else "tok0",
                        token_index=step,
                        is_first=(step == 0),
                        is_final=(step == num_out - 1),
                        ttft_ms=ttft_ms,
                        tpot_ms=float(np.mean(tpot_samples)),
                        prompt_tokens=prompt_tokens,
                        uncached_prompt_tokens=uncached_tokens,
                        prefix_hit_ratio=hit_ratio,
                        metadata={
                            "mode": "monolithic",
                            "gpu_hit_blocks": len(gpu_hits),
                            "cpu_hit_blocks": len(cpu_hits),
                            "p2p_pulled_blocks": len(p2p_pulled),
                            "total_blocks": total_blocks,
                            "dp_rank": chosen_rank.dp_rank if chosen_rank else None,
                            "wide_ep_all2all_ms": round(wide_ep_all2all_ms, 3),
                        },
                    )
                self._tpot_history.append(float(np.mean(tpot_samples)))
                self._total_completed += 1
            finally:
                self._running_reqs = max(0, self._running_reqs - 1)
                self._active_tokens = max(0, self._active_tokens - prompt_tokens - req.max_tokens)
                if chosen_rank is not None:
                    chosen_rank.active_requests = max(0, chosen_rank.active_requests - 1)
                    chosen_rank.kv_cache_usage = min(1.0, chosen_rank.active_requests / 8.0)

    def get_metrics(self) -> PodMetrics:
        avg_ttft = float(np.mean(self._ttft_history)) if self._ttft_history else 0.0
        avg_tpot = float(np.mean(self._tpot_history)) if self._tpot_history else 0.0
        p90_ttft = (
            float(np.percentile(list(self._ttft_history), 90)) if self._ttft_history else 0.0
        )
        p90_tpot = (
            float(np.percentile(list(self._tpot_history), 90)) if self._tpot_history else 0.0
        )
        hit_rate = float(np.mean(self._hit_ratio_history)) if self._hit_ratio_history else 0.0
        return PodMetrics(
            num_requests_running=self._running_reqs,
            num_requests_waiting=self._waiting_reqs,
            gpu_cache_usage_perc=self.cache.gpu_usage,
            cpu_cache_usage_perc=self.cache.cpu_usage,
            prefix_cache_hit_rate=hit_rate,
            active_tokens=self._active_tokens,
            avg_ttft_ms=avg_ttft,
            avg_tpot_ms=avg_tpot,
            p90_ttft_ms=p90_ttft,
            p90_tpot_ms=p90_tpot,
            total_completed=self._total_completed,
            healthy=True,
            wide_ep_ranks=[r.model_copy(deep=True) for r in self._wide_ep_ranks],
            scraped_at=time.time(),
        )

    def handle_kv_pull(self, block_hashes: list[str]) -> KVPullResponse:
        found: list[str] = []
        tiers: dict[str, str] = {}
        for h in block_hashes:
            if h in self.cache.gpu_blocks:
                found.append(h)
                tiers[h] = StorageTier.GPU.value
            elif h in self.cache.cpu_blocks:
                found.append(h)
                tiers[h] = StorageTier.CPU.value
        transfer_bytes = len(found) * self.block_size * self.profile.kv_bytes_per_token
        return KVPullResponse(
            source_pod_id=self.spec.pod_id,
            found_blocks=found,
            tier_by_block=tiers,
            transfer_bytes=transfer_bytes,
        )

    def fetch_kv_transfer(self, transfer_id: str) -> dict[str, Any] | None:
        return self._pending_transfers.pop(transfer_id, None)

    def evict_gpu_blocks(self, count: int) -> list[str]:
        return self.cache.evict_gpu(count)

    def reset_cache(self) -> None:
        self.cache.clear()
        self._pending_transfers.clear()

    def close(self) -> None:
        self.publisher.close()
