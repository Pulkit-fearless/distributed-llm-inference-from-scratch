"""Milestone 2: Multi-Tenant Flow Control — Centralized Saturation Gate & 3-Tier Queue.

First principles:
Why not let requests pile up inside individual vLLM workers?
- Once a request is pushed to a worker's local FIFO queue, the EPP loses scheduling control:
  a flood of low-priority batch jobs sitting in worker queues will head-of-line block a
  critical realtime request that arrives 50ms later!
- Therefore, `llm-d` centralizes queueing inside the EPP behind a **Saturation Gate**:
  - When the worker pool has headroom -> admit immediately (0ms queue delay).
  - When the worker pool is saturated -> hold incoming requests in EPP's **3-Tier Queue**:
    1. Tier 1 (Priority Bands): CRITICAL > STANDARD > BATCH (from `x-llm-d-inference-objective`).
    2. Tier 2 (Tenant Fairness): Deficit Round-Robin (DRR) across `x-llm-d-inference-fairness-id`
       within each priority band so one noisy tenant never starves peers.
    3. Tier 3 (Ordering): FIFO or EDF (Earliest Deadline First) within each tenant queue.
  - When queue capacity is exceeded -> shed lowest priority (`BATCH` first, then `STANDARD`)
    with HTTP 429 Too Many Requests before latency collapses for `CRITICAL` traffic.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from llmd_lite.protocol.types import (
    OBJECTIVE_TO_PRIORITY,
    ExtProcRequestArrival,
    PodSnapshot,
    PriorityBand,
)


@dataclass
class SaturationConfig:
    max_queue_per_pod: float = 4.0
    max_gpu_kv_util: float = 0.85
    max_in_flight_global: int = 32
    max_queued_requests: int = 128
    # Per-band queue admission ceilings (fraction of max_queued_requests)
    batch_shed_ratio: float = 0.50
    standard_shed_ratio: float = 0.85
    ordering: Literal["fifo", "edf"] = "fifo"
    drr_quantum: float = 1.0


@dataclass
class _QueuedItem:
    request: ExtProcRequestArrival
    priority: PriorityBand
    fairness_id: str
    enqueued_at: float
    deadline_ts: float
    event: asyncio.Event = field(default_factory=asyncio.Event)
    admitted: bool = False
    shed_reason: str = ""


class SaturationDetector:
    """Evaluates whether the downstream serving pool is saturated."""

    def __init__(self, config: SaturationConfig | None = None) -> None:
        self.config = config or SaturationConfig()

    def saturation_ratio(self, pods: list[PodSnapshot], in_flight: int) -> float:
        healthy = [p for p in pods if p.metrics.healthy]
        if not healthy:
            return 1.0
        avg_q = sum(p.queue_depth for p in healthy) / len(healthy)
        # Passive LRU prefix cache blocks on an idle GPU (0 running & 0 in-flight) are
        # instantly evictable and MUST NOT stall admission!
        if in_flight == 0 and avg_q == 0:
            return 0.0
        avg_kv = sum(p.metrics.gpu_cache_usage_perc for p in healthy) / len(healthy)
        q_ratio = avg_q / max(1.0, self.config.max_queue_per_pod)
        kv_ratio = avg_kv / max(0.05, self.config.max_gpu_kv_util) if avg_q > 0 else 0.0
        inflight_ratio = in_flight / max(1, self.config.max_in_flight_global)
        return max(q_ratio, kv_ratio, inflight_ratio)

    def is_saturated(self, pods: list[PodSnapshot], in_flight: int) -> bool:
        return self.saturation_ratio(pods, in_flight) >= 1.0


class FlowController:
    """Centralized in-EPP saturation gate + 3-Tier (Priority -> DRR Fairness -> Ordering) Queue."""

    def __init__(self, config: SaturationConfig | None = None) -> None:
        self.config = config or SaturationConfig()
        self.detector = SaturationDetector(self.config)

        # Tier 1: PriorityBand -> Tier 2: fairness_id -> Tier 3: list[_QueuedItem]
        self._bands: dict[PriorityBand, dict[str, list[_QueuedItem]]] = {
            band: {} for band in PriorityBand
        }
        # Round-robin tenant order and deficit counters per priority band
        self._tenant_ring: dict[PriorityBand, deque[str]] = {
            band: deque() for band in PriorityBand
        }
        self._deficits: dict[PriorityBand, dict[str, float]] = {
            band: {} for band in PriorityBand
        }

        self._in_flight: dict[str, float] = {}
        self._queued_count = 0
        self.total_admitted = 0
        self.total_shed = 0
        self.admitted_by_band: dict[str, int] = {b.value: 0 for b in PriorityBand}
        self.shed_by_band: dict[str, int] = {b.value: 0 for b in PriorityBand}
        self.admitted_by_tenant: dict[str, int] = {}

    @property
    def in_flight_count(self) -> int:
        return len(self._in_flight)

    @property
    def queued_count(self) -> int:
        return self._queued_count

    @staticmethod
    def resolve_priority(objective: str) -> PriorityBand:
        return OBJECTIVE_TO_PRIORITY.get(objective.lower().strip(), PriorityBand.STANDARD)

    def _band_queue_limit(self, band: PriorityBand) -> int:
        cap = self.config.max_queued_requests
        if band == PriorityBand.BATCH:
            return max(1, int(cap * self.config.batch_shed_ratio))
        if band == PriorityBand.STANDARD:
            return max(1, int(cap * self.config.standard_shed_ratio))
        return cap

    def _preempt_for(self, incoming: _QueuedItem) -> bool:
        """Evict one lower-priority (or noisy same-band) queued item to admit `incoming`."""
        # 1. Preempt strictly lower priority bands first (e.g., BATCH yields to STANDARD/CRITICAL)
        for victim_band in (PriorityBand.BATCH, PriorityBand.STANDARD):
            if victim_band.rank <= incoming.priority.rank:
                continue
            band_map = self._bands[victim_band]
            for tenant in list(band_map.keys()):
                q = band_map.get(tenant)
                if q:
                    victim = q.pop()  # shed newest lower-priority item
                    self._queued_count = max(0, self._queued_count - 1)
                    self.total_shed += 1
                    self.shed_by_band[victim_band.value] += 1
                    victim.admitted = False
                    victim.shed_reason = f"preempted by {incoming.priority.value} request"
                    victim.event.set()
                    return True

        # 2. Fair same-band preemption: if a noisy tenant holds >1 slots and incoming tenant has fewer
        same_map = self._bands[incoming.priority]
        incoming_depth = len(same_map.get(incoming.fairness_id, []))
        longest_tenant: str | None = None
        longest_len = incoming_depth + 1
        for tenant, q in same_map.items():
            if tenant != incoming.fairness_id and len(q) > longest_len:
                longest_tenant = tenant
                longest_len = len(q)
        if longest_tenant is not None:
            victim = same_map[longest_tenant].pop()
            self._queued_count = max(0, self._queued_count - 1)
            self.total_shed += 1
            self.shed_by_band[incoming.priority.value] += 1
            victim.admitted = False
            victim.shed_reason = f"fairness-preempted by tenant {incoming.fairness_id}"
            victim.event.set()
            return True
        return False

    def _enqueue(self, item: _QueuedItem) -> bool:
        if self._queued_count >= self._band_queue_limit(item.priority) and not self._preempt_for(
            item
        ):
            self.total_shed += 1
            self.shed_by_band[item.priority.value] += 1
            return False

        band_map = self._bands[item.priority]
        if item.fairness_id not in band_map:
            band_map[item.fairness_id] = []
            self._tenant_ring[item.priority].append(item.fairness_id)
            self._deficits[item.priority].setdefault(item.fairness_id, 0.0)

        q = band_map[item.fairness_id]
        q.append(item)
        if self.config.ordering == "edf":
            q.sort(key=lambda x: x.deadline_ts)
        self._queued_count += 1
        return True

    def _dequeue_next(self) -> _QueuedItem | None:
        """Pop the next request strictly honoring Tier 1 (Priority) -> Tier 2 (DRR) -> Tier 3."""
        for band in (PriorityBand.CRITICAL, PriorityBand.STANDARD, PriorityBand.BATCH):
            ring = self._tenant_ring[band]
            band_map = self._bands[band]
            deficits = self._deficits[band]

            visited = 0
            while ring and visited < len(ring) * 2:
                tenant = ring.popleft()
                q = band_map.get(tenant)
                if not q:
                    band_map.pop(tenant, None)
                    deficits.pop(tenant, None)
                    continue

                # Deficit Round-Robin: each visit grants quantum; cost is 1.0 per request
                deficits[tenant] = deficits.get(tenant, 0.0) + self.config.drr_quantum
                if deficits[tenant] >= 1.0:
                    deficits[tenant] -= 1.0
                    item = q.pop(0)
                    self._queued_count = max(0, self._queued_count - 1)
                    if q:
                        ring.append(tenant)
                    else:
                        band_map.pop(tenant, None)
                        deficits.pop(tenant, None)
                    return item
                ring.append(tenant)
                visited += 1
        return None

    async def acquire(
        self,
        req: ExtProcRequestArrival,
        pods: list[PodSnapshot],
        *,
        timeout_s: float = 30.0,
    ) -> tuple[bool, float, str]:
        """Gate admission; queues under saturation and sheds if queue ceiling is exceeded."""
        priority = self.resolve_priority(req.objective)
        start = time.perf_counter()

        # Fast path: unsaturated and no backlog waiting ahead of us
        if self._queued_count == 0 and not self.detector.is_saturated(pods, len(self._in_flight)):
            self._record_admit(req.request_id, priority, req.fairness_id)
            return True, 0.0, "immediate"

        deadline_s = (req.target_slo_ttft_ms / 1000.0) if req.target_slo_ttft_ms else timeout_s
        item = _QueuedItem(
            request=req,
            priority=priority,
            fairness_id=req.fairness_id,
            enqueued_at=time.time(),
            deadline_ts=time.time() + deadline_s,
        )
        if not self._enqueue(item):
            return False, 0.0, f"shed: {priority.value} queue ceiling reached"

        try:
            await asyncio.wait_for(item.event.wait(), timeout=timeout_s)
        except TimeoutError:
            self._remove_item(item)
            self.total_shed += 1
            self.shed_by_band[priority.value] += 1
            return False, (time.perf_counter() - start) * 1000.0, "shed: queue wait timeout"

        wait_ms = (time.perf_counter() - start) * 1000.0
        if not item.admitted:
            return False, wait_ms, item.shed_reason or "shed"
        return True, wait_ms, "queued_admitted"

    def _remove_item(self, item: _QueuedItem) -> None:
        q = self._bands[item.priority].get(item.fairness_id)
        if q and item in q:
            q.remove(item)
            self._queued_count = max(0, self._queued_count - 1)

    def _record_admit(self, request_id: str, priority: PriorityBand, fairness_id: str) -> None:
        self._in_flight[request_id] = time.time()
        self.total_admitted += 1
        self.admitted_by_band[priority.value] += 1
        self.admitted_by_tenant[fairness_id] = self.admitted_by_tenant.get(fairness_id, 0) + 1

    def release(self, request_id: str, pods: list[PodSnapshot] | None = None) -> None:
        """Mark request complete and wake next highest-priority/fair queued request(s)."""
        self._in_flight.pop(request_id, None)
        self.dispatch_waiting(pods or [])

    def dispatch_waiting(self, pods: list[PodSnapshot]) -> int:
        """Wake queued items while capacity remains below saturation."""
        woken = 0
        while self._queued_count > 0:
            if pods and self.detector.is_saturated(pods, len(self._in_flight)):
                break
            if not pods and len(self._in_flight) >= self.config.max_in_flight_global:
                break
            nxt = self._dequeue_next()
            if nxt is None:
                break
            self._record_admit(nxt.request.request_id, nxt.priority, nxt.fairness_id)
            nxt.admitted = True
            nxt.event.set()
            woken += 1
        return woken

    def stats(self) -> dict[str, object]:
        return {
            "in_flight": len(self._in_flight),
            "queued": self._queued_count,
            "total_admitted": self.total_admitted,
            "total_shed": self.total_shed,
            "admitted_by_band": dict(self.admitted_by_band),
            "shed_by_band": dict(self.shed_by_band),
            "admitted_by_tenant": dict(self.admitted_by_tenant),
        }
