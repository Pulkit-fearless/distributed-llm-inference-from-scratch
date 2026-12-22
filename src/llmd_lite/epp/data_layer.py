"""EPP data layer: pod discovery registry + periodic `/metrics` scraper.

Metrics are only as fresh as the last scrape. Scorers and the saturation detector see the
snapshot taken at `scraped_at` (EPP clock), which is exactly the staleness llm-d has to live
with (default refresh 50 ms; staleness threshold 200 ms). In-process pods (DES / tests) can
register a `local_engine` provider; it is *also* sampled on the scrape interval unless
`oracle=True` is passed explicitly, so experiments don't accidentally get zero-staleness
"oracle" metrics.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import Callable
from typing import Any

import httpx

from llmd_lite import clock
from llmd_lite.protocol.types import DpRankState, PodMetrics, PodRole, PodSnapshot, PodSpec

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$"
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"')
_RANK_METRICS = {
    "llmd:dp_rank_running": "active_requests",
    "llmd:dp_rank_waiting": "waiting_requests",
    "llmd:dp_rank_kv_usage": "kv_cache_usage",
}


def parse_prometheus_metrics(text: str) -> PodMetrics:
    """Parse vLLM-style + llmd Prometheus exposition text into a PodMetrics snapshot."""
    values: dict[str, float] = {}
    ranks: dict[int, dict[str, float]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name, raw_labels, raw_val = m.group(1), m.group(2) or "", m.group(3)
        val = float(raw_val)
        if name in _RANK_METRICS:
            labels = dict(_LABEL_RE.findall(raw_labels))
            if "dp_rank" in labels:
                ranks.setdefault(int(labels["dp_rank"]), {})[_RANK_METRICS[name]] = val
        else:
            values[name] = val

    return PodMetrics(
        num_requests_running=int(values.get("vllm:num_requests_running", 0)),
        num_requests_waiting=int(values.get("vllm:num_requests_waiting", 0)),
        gpu_cache_usage_perc=float(values.get("vllm:gpu_cache_usage_perc", 0.0)),
        cpu_cache_usage_perc=float(values.get("vllm:cpu_cache_usage_perc", 0.0)),
        prefix_cache_hit_rate=float(values.get("vllm:prefix_cache_hit_rate", 0.0)),
        active_tokens=int(values.get("llmd:active_tokens", 0)),
        kv_events_seq=int(values.get("llmd:kv_events_seq", 0)),
        avg_ttft_ms=float(values.get("llmd:avg_ttft_ms", 0.0)),
        avg_tpot_ms=float(values.get("llmd:avg_tpot_ms", 0.0)),
        p90_ttft_ms=float(values.get("llmd:p90_ttft_ms", 0.0)),
        p90_tpot_ms=float(values.get("llmd:p90_tpot_ms", 0.0)),
        total_completed=int(values.get("llmd:total_completed", 0)),
        healthy=True,
        dp_ranks=[
            DpRankState(
                dp_rank=r,
                active_requests=int(v.get("active_requests", 0)),
                waiting_requests=int(v.get("waiting_requests", 0)),
                kv_cache_usage=float(v.get("kv_cache_usage", 0.0)),
            )
            for r, v in sorted(ranks.items())
        ],
        scraped_at=clock.now(),
    )


class DataLayer:
    """Pod discovery registry + async `/metrics` scraper powering EPP scheduling."""

    def __init__(
        self,
        scrape_interval_s: float = 0.05,
        scrape_timeout_s: float = 1.5,
        unhealthy_after_failures: int = 3,
    ) -> None:
        self.scrape_interval_s = scrape_interval_s
        self.scrape_timeout_s = scrape_timeout_s
        self.unhealthy_after_failures = unhealthy_after_failures
        self._pods: dict[str, PodSnapshot] = {}
        self._local_providers: dict[str, Any] = {}
        self._oracle: set[str] = set()
        self._failures: dict[str, int] = {}
        self._on_pod_registered: list[Callable[[PodSpec], Any]] = []
        self._on_pod_removed: list[Callable[[PodSpec], Any]] = []
        self._on_scraped: list[Callable[[str, PodMetrics], Any]] = []
        self._task: asyncio.Task[None] | None = None
        self._client: httpx.AsyncClient | None = None
        self.scrapes = 0

    def add_discovery_hooks(
        self,
        on_register: Callable[[PodSpec], Any] | None = None,
        on_remove: Callable[[PodSpec], Any] | None = None,
        on_scraped: Callable[[str, PodMetrics], Any] | None = None,
    ) -> None:
        if on_register is not None:
            self._on_pod_registered.append(on_register)
        if on_remove is not None:
            self._on_pod_removed.append(on_remove)
        if on_scraped is not None:
            self._on_scraped.append(on_scraped)

    def register_pod(
        self, spec: PodSpec, *, local_engine: Any = None, oracle: bool = False
    ) -> PodSnapshot:
        # Never-scraped pods start with metrics older than any staleness threshold.
        snap = PodSnapshot(spec=spec, metrics=PodMetrics(scraped_at=-1e9))
        self._pods[spec.pod_id] = snap
        if local_engine is not None:
            self._local_providers[spec.pod_id] = local_engine
            self._sample_local(spec.pod_id)
            if oracle:
                self._oracle.add(spec.pod_id)
        for hook in self._on_pod_registered:
            hook(spec)
        return snap

    def unregister_pod(self, pod_id: str) -> None:
        snap = self._pods.pop(pod_id, None)
        self._local_providers.pop(pod_id, None)
        self._oracle.discard(pod_id)
        self._failures.pop(pod_id, None)
        if snap is not None:
            for hook in self._on_pod_removed:
                hook(snap.spec)

    def update_metrics(self, pod_id: str, metrics: PodMetrics) -> None:
        if pod_id in self._pods:
            self._pods[pod_id].metrics = metrics
            for hook in self._on_scraped:
                hook(pod_id, metrics)

    def _sample_local(self, pod_id: str) -> None:
        metrics = self._local_providers[pod_id].get_metrics()
        metrics.scraped_at = clock.now()
        self.update_metrics(pod_id, metrics)

    def get_snapshot(self, pod_id: str) -> PodSnapshot | None:
        if pod_id in self._oracle:
            self._sample_local(pod_id)
        return self._pods.get(pod_id)

    def list_snapshots(self, role: PodRole | None = None) -> list[PodSnapshot]:
        for pod_id in self._oracle:
            self._sample_local(pod_id)
        return [s for s in self._pods.values() if role is None or s.spec.role == role]

    async def scrape_once(self) -> None:
        """Sample local providers and concurrently scrape `/metrics` of all remote pods."""
        self.scrapes += 1
        for pod_id in list(self._local_providers):
            if pod_id not in self._oracle:
                self._sample_local(pod_id)
        remote_ids = [pid for pid in self._pods if pid not in self._local_providers]
        if not remote_ids:
            return
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.scrape_timeout_s)
        client = self._client

        async def _scrape_one(pid: str) -> None:
            snap = self._pods.get(pid)
            if snap is None:
                return
            try:
                resp = await client.get(f"{snap.spec.url.rstrip('/')}/metrics")
                resp.raise_for_status()
                parsed = parse_prometheus_metrics(resp.text)
            except Exception:
                # Keep the old snapshot: it ages past the staleness threshold, which the
                # saturation detector treats as "no headroom"; repeated failures => unhealthy.
                self._failures[pid] = self._failures.get(pid, 0) + 1
                if self._failures[pid] >= self.unhealthy_after_failures:
                    snap.metrics = snap.metrics.model_copy(update={"healthy": False})
                return
            self._failures[pid] = 0
            if pid in self._pods:
                self.update_metrics(pid, parsed)

        await asyncio.gather(*(_scrape_one(pid) for pid in remote_ids))

    def start_polling(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._poll_loop())

    async def _poll_loop(self) -> None:
        while True:
            with contextlib.suppress(Exception):
                await self.scrape_once()
            await asyncio.sleep(self.scrape_interval_s)

    async def stop_polling(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None
