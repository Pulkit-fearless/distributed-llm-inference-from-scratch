"""Milestone 1: EPP Data Layer — Pod Discovery and Async Prometheus `/metrics` Poller."""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from typing import Any

import httpx

from llmd_lite.protocol.types import PodMetrics, PodRole, PodSnapshot, PodSpec, WideEpRankState

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$"
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"')


def parse_prometheus_metrics(text: str) -> PodMetrics:
    """Parse vLLM + llm-d Prometheus exposition text into a structured PodMetrics snapshot."""
    values: dict[str, float] = {}
    rank_active: dict[int, int] = {}
    rank_kv: dict[int, float] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        metric_name, raw_labels, raw_val = m.group(1), m.group(2) or "", m.group(3)
        val = float(raw_val)
        if metric_name in ("llmd:wide_ep_rank_active", "llmd:wide_ep_rank_kv_usage"):
            labels = dict(_LABEL_RE.findall(raw_labels))
            if "dp_rank" in labels:
                r = int(labels["dp_rank"])
                if metric_name == "llmd:wide_ep_rank_active":
                    rank_active[r] = int(val)
                else:
                    rank_kv[r] = val
        else:
            values[metric_name] = val

    wide_ep_ranks = [
        WideEpRankState(
            dp_rank=r,
            active_requests=rank_active.get(r, 0),
            kv_cache_usage=rank_kv.get(r, 0.0),
        )
        for r in sorted(set(rank_active) | set(rank_kv))
    ]

    return PodMetrics(
        num_requests_running=int(values.get("vllm:num_requests_running", 0)),
        num_requests_waiting=int(values.get("vllm:num_requests_waiting", 0)),
        gpu_cache_usage_perc=float(values.get("vllm:gpu_cache_usage_perc", 0.0)),
        cpu_cache_usage_perc=float(values.get("vllm:cpu_cache_usage_perc", 0.0)),
        prefix_cache_hit_rate=float(values.get("vllm:prefix_cache_hit_rate", 0.0)),
        active_tokens=int(values.get("llmd:active_tokens", 0)),
        avg_ttft_ms=float(values.get("llmd:avg_ttft_ms", 0.0)),
        avg_tpot_ms=float(values.get("llmd:avg_tpot_ms", 0.0)),
        p90_ttft_ms=float(values.get("llmd:p90_ttft_ms", 0.0)),
        p90_tpot_ms=float(values.get("llmd:p90_tpot_ms", 0.0)),
        total_completed=int(values.get("llmd:total_completed", 0)),
        healthy=True,
        wide_ep_ranks=wide_ep_ranks,
        scraped_at=time.time(),
    )


class DataLayer:
    """Pod discovery registry + async `/metrics` scraper powering EPP scheduling."""

    def __init__(self, scrape_interval_s: float = 0.25, scrape_timeout_s: float = 1.5) -> None:
        self.scrape_interval_s = scrape_interval_s
        self.scrape_timeout_s = scrape_timeout_s
        self._pods: dict[str, PodSnapshot] = {}
        # Optional direct metric providers (used by in-process tests/experiments without HTTP wait)
        self._local_metric_providers: dict[str, Any] = {}
        self._on_pod_registered: list[Any] = []
        self._on_pod_removed: list[Any] = []
        self._task: asyncio.Task[None] | None = None
        self._running = False

    def add_discovery_hooks(self, on_register: Any = None, on_remove: Any = None) -> None:
        if on_register is not None:
            self._on_pod_registered.append(on_register)
        if on_remove is not None:
            self._on_pod_removed.append(on_remove)

    def register_pod(self, spec: PodSpec, *, local_engine: Any = None) -> PodSnapshot:
        snap = PodSnapshot(spec=spec, metrics=PodMetrics())
        self._pods[spec.pod_id] = snap
        if local_engine is not None:
            self._local_metric_providers[spec.pod_id] = local_engine
            snap.metrics = local_engine.get_metrics()
        for hook in self._on_pod_registered:
            hook(spec)
        return snap

    def unregister_pod(self, pod_id: str) -> None:
        snap = self._pods.pop(pod_id, None)
        self._local_metric_providers.pop(pod_id, None)
        if snap is not None:
            for hook in self._on_pod_removed:
                hook(snap.spec)

    def update_metrics(self, pod_id: str, metrics: PodMetrics) -> None:
        if pod_id in self._pods:
            self._pods[pod_id].metrics = metrics

    def get_snapshot(self, pod_id: str) -> PodSnapshot | None:
        snap = self._pods.get(pod_id)
        if snap is not None and pod_id in self._local_metric_providers:
            snap.metrics = self._local_metric_providers[pod_id].get_metrics()
        return snap

    def list_snapshots(self, role: PodRole | None = None) -> list[PodSnapshot]:
        snaps: list[PodSnapshot] = []
        for pod_id, snap in self._pods.items():
            if pod_id in self._local_metric_providers:
                snap.metrics = self._local_metric_providers[pod_id].get_metrics()
            if role is None or snap.spec.role == role:
                snaps.append(snap)
        return snaps

    async def scrape_once(self) -> None:
        """Concurrently scrape `/metrics` from all registered remote HTTP pods."""
        remote_ids = [
            pid for pid in self._pods if pid not in self._local_metric_providers
        ]
        if not remote_ids:
            return

        async with httpx.AsyncClient(timeout=self.scrape_timeout_s) as client:
            async def _scrape_one(pid: str) -> None:
                snap = self._pods.get(pid)
                if snap is None:
                    return
                try:
                    resp = await client.get(f"{snap.spec.url.rstrip('/')}/metrics")
                    if resp.status_code == 200:
                        parsed = parse_prometheus_metrics(resp.text)
                        # Preserve static hot_experts metadata if present on previous snapshot
                        if parsed.wide_ep_ranks and snap.metrics.wide_ep_ranks:
                            old_by_rank = {r.dp_rank: r for r in snap.metrics.wide_ep_ranks}
                            for r in parsed.wide_ep_ranks:
                                if r.dp_rank in old_by_rank:
                                    r.hot_experts = old_by_rank[r.dp_rank].hot_experts
                        snap.metrics = parsed
                    else:
                        snap.metrics.healthy = False
                except Exception:
                    snap.metrics.healthy = False

            await asyncio.gather(*(_scrape_one(pid) for pid in remote_ids))

    def start_polling(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._poll_loop())

    async def _poll_loop(self) -> None:
        while self._running:
            await self.scrape_once()
            await asyncio.sleep(self.scrape_interval_s)

    async def stop_polling(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
