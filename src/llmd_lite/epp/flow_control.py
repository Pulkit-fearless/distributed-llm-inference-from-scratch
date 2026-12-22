"""Multi-tenant flow control: saturation gate + 3-tier queue (band -> fairness -> ordering).

First principles
----------------
Why queue in the EPP rather than in each model server? Once a request sits in a worker's
local FIFO, nobody can reorder it: a burst of batch jobs head-of-line blocks a critical
request that arrives 50 ms later. So the EPP admits requests to the pool only while the pool
has headroom, and holds the rest in its own queues where priority and fairness still apply.

1. Saturation (when may we dispatch?) — `SaturationDetector`
   * `utilization` (default; llm-d Router's utilization-detector): per endpoint
     `score = max(waiting' / queue_threshold, kv_usage / kv_threshold)` where
     `waiting' = waiting + max(0, in_flight - (waiting + running))` corrects scrape lag with
     the requests this EPP dispatched that the last scrape cannot reflect yet. Endpoints with
     stale (older than `metrics_staleness_s`) or missing metrics score 1.0 ("saturated"
     staleness policy) or are ignored. Pool saturation = average score; saturated iff >= 1.
     Requests admitted by the gate but not yet routed to a pod are spread evenly over the
     endpoints' waiting terms; otherwise one dispatcher pass could admit an unbounded burst.
   * `headroom` (GIE <= v0.5 SaturationDetector): saturated iff NO pod has fresh metrics with
     `waiting <= queue_threshold` and `kv_usage <= kv_threshold`.
   * optional `max_in_flight_global`: a concurrency cap combined with `max()` (upstream has a
     separate concurrency detector and a max-combinator).
   Defaults (5 waiting, 0.8 KV, 200 ms staleness) are upstream's defaults.

2. Ordering of what's queued
   * Tier 1, priority bands: CRITICAL > STANDARD > BATCH, strictly.
   * Tier 2, fairness across flows (= tenants, `x-llm-d-inference-fairness-id`) within a band:
     Deficit Round Robin charged in *estimated tokens* (prompt + max_tokens), so a tenant
     sending 4k-token requests gets the same token share as one sending 100-token requests,
     not 40x more (which plain request round-robin would give).
   * Tier 3, ordering within a flow: FCFS or EDF. EDF orders by the request's own deadline
     `enqueue_time + SLO_TTFT` (per-request `x-llm-d-slo-ttft-ms`, else the tenant's SLO).
     Because ordering is per flow, a client choosing a tight SLO only reorders its *own*
     requests. With identical SLOs in a flow EDF degenerates to FCFS — by construction.

3. Lifecycle safety
   Real ext_proc is one bidirectional gRPC stream per request, so the EPP sees the end of the
   request (or the client vanishing) on the same stream and can't "lose" a completion. Here
   arrival and completion are two independent HTTP calls, so a lost completion would leak an
   in-flight slot forever. Admission therefore creates a *lease* with a TTL; a periodic
   dispatcher loop reaps expired leases, expires queued items past their queue TTL, and
   re-checks saturation (so a queue that is blocked by metrics, not by our own in-flight
   requests, drains as soon as the metrics improve). Admission/shedding is a single state
   transition (QUEUED -> ADMITTED | SHED), so a timeout racing with an admission can't both
   create a lease and report "shed".
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import heapq
import itertools
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from llmd_lite import clock
from llmd_lite.protocol.types import (
    OBJECTIVE_TO_PRIORITY,
    ExtProcRequestArrival,
    PodSnapshot,
    PriorityBand,
)


@dataclass
class SaturationConfig:
    queue_depth_threshold: float = 5.0
    kv_cache_util_threshold: float = 0.8
    metrics_staleness_s: float = 0.2
    policy: Literal["utilization", "headroom"] = "utilization"
    stale_policy: Literal["saturated", "ignore"] = "saturated"
    max_in_flight_global: int | None = None
    max_queued_requests: int = 128
    # Per-band queue admission ceilings (fraction of max_queued_requests)
    batch_shed_ratio: float = 0.50
    standard_shed_ratio: float = 0.85
    ordering: Literal["fcfs", "edf"] = "fcfs"
    drr_quantum_tokens: float = 512.0
    # "tokens": charge prompt + max_tokens (fair in work); "requests": charge 1 (ablation).
    drr_cost: Literal["tokens", "requests"] = "tokens"
    queue_ttl_s: float = 30.0
    lease_ttl_s: float = 300.0
    dispatch_interval_s: float = 0.005


class _State(Enum):
    QUEUED = "queued"
    ADMITTED = "admitted"
    SHED = "shed"


_seq = itertools.count()


@dataclass
class _QueuedItem:
    request: ExtProcRequestArrival
    priority: PriorityBand
    fairness_id: str
    cost: float
    enqueued_at: float
    deadline: float
    expires_at: float
    seq: int = field(default_factory=lambda: next(_seq))
    future: asyncio.Future[None] | None = None
    state: _State = _State.QUEUED
    shed_reason: str = ""

    def sort_key(self, ordering: str) -> tuple[float, int]:
        return (self.deadline, self.seq) if ordering == "edf" else (float(self.seq), self.seq)


@dataclass
class Lease:
    request_id: str
    priority: PriorityBand
    fairness_id: str
    cost: float
    admitted_at: float
    expires_at: float
    pods: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class AdmitResult:
    admitted: bool
    queue_wait_ms: float
    reason: str


class SaturationDetector:
    """Decides whether the pool has headroom for one more request."""

    def __init__(self, config: SaturationConfig | None = None) -> None:
        self.config = config or SaturationConfig()

    def _stale(self, p: PodSnapshot, now: float) -> bool:
        return (not p.metrics.healthy) or p.metrics_age_s(now) > self.config.metrics_staleness_s

    def endpoint_score(self, p: PodSnapshot, now: float, extra_waiting: float = 0.0) -> float:
        if self._stale(p, now):
            return 1.0
        cfg = self.config
        q = (p.effective_waiting + extra_waiting) / max(1e-9, cfg.queue_depth_threshold)
        kv = p.metrics.gpu_cache_usage_perc / max(1e-9, cfg.kv_cache_util_threshold)
        return max(q, kv)

    def saturation_ratio(self, pods: list[PodSnapshot], in_flight: int = 0, unrouted: int = 0) -> float:
        cfg = self.config
        now = clock.now()
        fresh = [p for p in pods if not self._stale(p, now)]
        extra = unrouted / max(1, len(fresh))
        if not pods:
            sat = 1.0
        elif cfg.policy == "headroom":
            has_headroom = any(
                p.effective_waiting + extra <= cfg.queue_depth_threshold
                and p.metrics.gpu_cache_usage_perc <= cfg.kv_cache_util_threshold
                for p in fresh
            )
            sat = 0.0 if has_headroom else 1.0
        else:
            scores = [
                self.endpoint_score(p, now, extra)
                for p in pods
                if not (cfg.stale_policy == "ignore" and self._stale(p, now))
            ]
            sat = sum(scores) / len(scores) if scores else 0.0
        if cfg.max_in_flight_global:
            sat = max(sat, in_flight / cfg.max_in_flight_global)
        return sat

    def is_saturated(self, pods: list[PodSnapshot], in_flight: int = 0, unrouted: int = 0) -> bool:
        return self.saturation_ratio(pods, in_flight, unrouted) >= 1.0


class FlowController:
    """In-EPP saturation gate + 3-tier queue with leases, a dispatcher loop and DRR/EDF."""

    def __init__(
        self,
        config: SaturationConfig | None = None,
        *,
        pods_provider: Callable[[], list[PodSnapshot]] | None = None,
    ) -> None:
        self.config = config or SaturationConfig()
        self.detector = SaturationDetector(self.config)
        self.pods_provider = pods_provider

        # band -> tenant -> items sorted by ordering key
        self._flows: dict[PriorityBand, dict[str, list[_QueuedItem]]] = {b: {} for b in PriorityBand}
        self._ring: dict[PriorityBand, deque[str]] = {b: deque() for b in PriorityBand}
        self._deficit: dict[PriorityBand, dict[str, float]] = {b: {} for b in PriorityBand}
        self._turn_started: dict[PriorityBand, set[str]] = {b: set() for b in PriorityBand}
        self._queued_count = 0

        self._leases: dict[str, Lease] = {}
        # Min-heaps for O(log n) expiry: (expires_at, seq, object); stale entries are skipped.
        self._lease_heap: list[tuple[float, int, Lease]] = []
        self._queue_heap: list[tuple[float, int, _QueuedItem]] = []
        self._task: asyncio.Task[None] | None = None
        self._last_pods: list[PodSnapshot] = []

        self.total_admitted = 0
        self.total_shed = 0
        self.leases_reaped = 0
        self.queue_expired = 0
        self.admitted_by_band: dict[str, int] = {b.value: 0 for b in PriorityBand}
        self.shed_by_band: dict[str, int] = {b.value: 0 for b in PriorityBand}
        self.admitted_by_tenant: dict[str, int] = {}
        self.admitted_tokens_by_tenant: dict[str, float] = {}
        self.queue_wait_samples_ms: deque[float] = deque(maxlen=512)

    # ------------------------------------------------------------------ introspection

    @property
    def in_flight_count(self) -> int:
        return len(self._leases)

    @property
    def queued_count(self) -> int:
        return self._queued_count

    def pod_in_flight(self) -> Counter[str]:
        counts: Counter[str] = Counter()
        for lease in self._leases.values():
            counts.update(lease.pods)
        return counts

    def get_lease(self, request_id: str) -> Lease | None:
        return self._leases.get(request_id)

    @staticmethod
    def resolve_priority(objective: str) -> PriorityBand:
        return OBJECTIVE_TO_PRIORITY.get(objective.lower().strip(), PriorityBand.STANDARD)

    def _pods(self, pods: list[PodSnapshot] | None = None) -> list[PodSnapshot]:
        if pods is not None:
            self._last_pods = pods
            return pods
        if self.pods_provider is not None:
            return self.pods_provider()
        return self._last_pods

    @property
    def unrouted_count(self) -> int:
        return sum(1 for lease in self._leases.values() if not lease.pods)

    def saturation(self, pods: list[PodSnapshot] | None = None) -> float:
        return self.detector.saturation_ratio(self._pods(pods), len(self._leases), self.unrouted_count)

    # ------------------------------------------------------------------ dispatcher loop

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run(self) -> None:
        while True:
            self.tick()
            await asyncio.sleep(self.config.dispatch_interval_s)

    def tick(self, pods: list[PodSnapshot] | None = None) -> int:
        """Reap expired leases, expire stale queued items, dispatch while there is headroom."""
        now = clock.now()
        while self._lease_heap and self._lease_heap[0][0] <= now:
            _, _, lease = heapq.heappop(self._lease_heap)
            if self._leases.get(lease.request_id) is lease:
                del self._leases[lease.request_id]
                self.leases_reaped += 1
        while self._queue_heap and self._queue_heap[0][0] <= now:
            _, _, item = heapq.heappop(self._queue_heap)
            if item.state == _State.QUEUED:
                self.queue_expired += 1
                self._shed(item, "shed: queue TTL expired", count=True)
        return self.dispatch_waiting(pods)

    # ------------------------------------------------------------------ admission

    def _band_queue_limit(self, band: PriorityBand) -> int:
        cap = self.config.max_queued_requests
        if band == PriorityBand.BATCH:
            return max(1, int(cap * self.config.batch_shed_ratio))
        if band == PriorityBand.STANDARD:
            return max(1, int(cap * self.config.standard_shed_ratio))
        return cap

    async def acquire(
        self,
        req: ExtProcRequestArrival,
        pods: list[PodSnapshot] | None = None,
        *,
        cost: float = 1.0,
        timeout_s: float | None = None,
    ) -> AdmitResult:
        priority = self.resolve_priority(req.objective)
        start = clock.now()
        pods = self._pods(pods)
        if self.config.drr_cost == "requests":
            cost = 1.0

        if self._queued_count == 0 and not self.detector.is_saturated(
            pods, len(self._leases), self.unrouted_count
        ):
            self._record_admit(req.request_id, priority, req.fairness_id, cost)
            self.queue_wait_samples_ms.append(0.0)
            return AdmitResult(True, 0.0, "immediate")

        ttl = timeout_s if timeout_s is not None else self.config.queue_ttl_s
        slo_s = (req.target_slo_ttft_ms / 1000.0) if req.target_slo_ttft_ms else ttl
        loop = asyncio.get_running_loop()
        item = _QueuedItem(
            request=req,
            priority=priority,
            fairness_id=req.fairness_id,
            cost=max(1.0, cost),
            enqueued_at=start,
            deadline=start + slo_s,
            expires_at=start + ttl,
            future=loop.create_future(),
        )
        if not self._enqueue(item):
            return AdmitResult(False, 0.0, f"shed: {priority.value} queue ceiling reached")

        # The dispatcher may be able to admit right away (e.g. saturation was only from metrics).
        self.dispatch_waiting(pods)
        assert item.future is not None
        try:
            # Backstop timeout in case the dispatcher loop isn't running; the loop normally
            # expires the item itself at `expires_at`.
            await asyncio.wait_for(asyncio.shield(item.future), timeout=ttl + 0.05)
        except TimeoutError:
            if item.state == _State.QUEUED:
                self.queue_expired += 1
                self._shed(item, "shed: queue TTL expired", count=True)
        except asyncio.CancelledError:
            # Caller went away: never leave a lease or a queued item behind.
            if item.state == _State.QUEUED:
                self._shed(item, "cancelled", count=False)
            elif item.state == _State.ADMITTED:
                self.release(req.request_id)
            raise

        wait_ms = (clock.now() - start) * 1000.0
        if item.state == _State.ADMITTED:
            self.queue_wait_samples_ms.append(wait_ms)
            return AdmitResult(True, wait_ms, "queued_admitted")
        return AdmitResult(False, wait_ms, item.shed_reason or "shed")

    def _enqueue(self, item: _QueuedItem) -> bool:
        if self._queued_count >= self._band_queue_limit(item.priority) and not self._preempt_for(item):
            self.total_shed += 1
            self.shed_by_band[item.priority.value] += 1
            item.state = _State.SHED
            return False
        band_map = self._flows[item.priority]
        if item.fairness_id not in band_map:
            band_map[item.fairness_id] = []
            self._ring[item.priority].append(item.fairness_id)
            self._deficit[item.priority].setdefault(item.fairness_id, 0.0)
        q = band_map[item.fairness_id]
        ordering = self.config.ordering
        bisect.insort_right(q, item, key=lambda i: i.sort_key(ordering))
        self._queued_count += 1
        heapq.heappush(self._queue_heap, (item.expires_at, item.seq, item))
        return True

    def _remove(self, item: _QueuedItem) -> None:
        band_map = self._flows[item.priority]
        q = band_map.get(item.fairness_id)
        if q and item in q:
            q.remove(item)
            self._queued_count -= 1
            if not q:
                self._drop_flow(item.priority, item.fairness_id)

    def _drop_flow(self, band: PriorityBand, tenant: str) -> None:
        self._flows[band].pop(tenant, None)
        with contextlib.suppress(ValueError):
            self._ring[band].remove(tenant)
        self._deficit[band].pop(tenant, None)
        self._turn_started[band].discard(tenant)

    def _shed(self, item: _QueuedItem, reason: str, *, count: bool) -> None:
        if item.state != _State.QUEUED:
            return
        self._remove(item)
        item.state = _State.SHED
        item.shed_reason = reason
        if count:
            self.total_shed += 1
            self.shed_by_band[item.priority.value] += 1
        if item.future is not None and not item.future.done():
            item.future.set_result(None)

    def _preempt_for(self, incoming: _QueuedItem) -> bool:
        """Evict the newest strictly-lower-priority item, else the newest item of the tenant
        that holds the most queue slots in the same band (if it holds more than the incoming
        tenant would after enqueueing)."""
        for victim_band in (PriorityBand.BATCH, PriorityBand.STANDARD):
            if victim_band.rank <= incoming.priority.rank:
                continue
            for q in self._flows[victim_band].values():
                if q:
                    victim = max(q, key=lambda i: i.seq)
                    self._shed(victim, f"preempted by {incoming.priority.value} request", count=True)
                    return True
        same = self._flows[incoming.priority]
        longest_len = len(same.get(incoming.fairness_id, [])) + 1
        longest: str | None = None
        for tenant, q in same.items():
            if tenant != incoming.fairness_id and len(q) > longest_len:
                longest, longest_len = tenant, len(q)
        if longest is not None:
            victim = max(same[longest], key=lambda i: i.seq)
            self._shed(victim, f"fairness-preempted by tenant {incoming.fairness_id}", count=True)
            return True
        return False

    def _dequeue_next(self) -> _QueuedItem | None:
        """Strict priority across bands; token-cost DRR across flows within a band."""
        quantum = 1.0 if self.config.drr_cost == "requests" else max(1.0, self.config.drr_quantum_tokens)
        for band in (PriorityBand.CRITICAL, PriorityBand.STANDARD, PriorityBand.BATCH):
            ring = self._ring[band]
            flows = self._flows[band]
            deficit = self._deficit[band]
            started = self._turn_started[band]
            while ring:
                tenant = ring[0]
                q = flows.get(tenant)
                if not q:
                    self._drop_flow(band, tenant)
                    continue
                if tenant not in started:
                    deficit[tenant] = deficit.get(tenant, 0.0) + quantum
                    started.add(tenant)
                head = q[0]
                if head.cost <= deficit[tenant]:
                    deficit[tenant] -= head.cost
                    q.pop(0)
                    self._queued_count -= 1
                    if not q:
                        self._drop_flow(band, tenant)  # idle flows don't bank credit
                    return head
                started.discard(tenant)
                ring.rotate(-1)
        return None

    def _record_admit(
        self, request_id: str, priority: PriorityBand, fairness_id: str, cost: float
    ) -> Lease:
        now = clock.now()
        lease = Lease(
            request_id=request_id,
            priority=priority,
            fairness_id=fairness_id,
            cost=cost,
            admitted_at=now,
            expires_at=now + self.config.lease_ttl_s,
        )
        self._leases[request_id] = lease
        heapq.heappush(self._lease_heap, (lease.expires_at, next(_seq), lease))
        self.total_admitted += 1
        self.admitted_by_band[priority.value] += 1
        self.admitted_by_tenant[fairness_id] = self.admitted_by_tenant.get(fairness_id, 0) + 1
        self.admitted_tokens_by_tenant[fairness_id] = (
            self.admitted_tokens_by_tenant.get(fairness_id, 0.0) + cost
        )
        return lease

    def attach(self, request_id: str, *, pods: tuple[str, ...], meta: dict[str, Any]) -> None:
        lease = self._leases.get(request_id)
        if lease is not None:
            lease.pods = pods or ("?",)
            lease.meta = meta

    def release(self, request_id: str, pods: list[PodSnapshot] | None = None) -> Lease | None:
        """Idempotent: releasing an unknown/expired lease is a no-op."""
        lease = self._leases.pop(request_id, None)
        self.dispatch_waiting(pods)
        return lease

    def dispatch_waiting(self, pods: list[PodSnapshot] | None = None) -> int:
        woken = 0
        while self._queued_count > 0:
            current = self._pods(pods)
            if self.detector.is_saturated(current, len(self._leases), self.unrouted_count):
                break
            nxt = self._dequeue_next()
            if nxt is None:
                break
            self._record_admit(nxt.request.request_id, nxt.priority, nxt.fairness_id, nxt.cost)
            nxt.state = _State.ADMITTED
            if nxt.future is not None and not nxt.future.done():
                nxt.future.set_result(None)
            woken += 1
            # Re-read pods from the provider so the in-flight credit of the admission counts.
            pods = None
        return woken

    def stats(self) -> dict[str, object]:
        return {
            "in_flight": len(self._leases),
            "queued": self._queued_count,
            "total_admitted": self.total_admitted,
            "total_shed": self.total_shed,
            "leases_reaped": self.leases_reaped,
            "queue_expired": self.queue_expired,
            "admitted_by_band": dict(self.admitted_by_band),
            "shed_by_band": dict(self.shed_by_band),
            "admitted_by_tenant": dict(self.admitted_by_tenant),
            "admitted_tokens_by_tenant": dict(self.admitted_tokens_by_tenant),
        }
