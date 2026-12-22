"""Discrete-event cluster harness: the real EPP + simulated pods on one virtual clock.

Each request is a coroutine that plays the proxy and routing sidecar: it calls
`EndpointPicker.on_request_arrival`, runs the request on the chosen simulated pod(s) (P/D:
phase 1 on the prefill pod, KV transfer, phase 2 on the decode pod), timestamps the first and
last token on the virtual clock, and reports `on_response_complete` exactly like the proxy.

What the EPP sees is deliberately realistic:
  * pod metrics are *sampled* every `scrape_interval_s` (default 50 ms, llm-d's default),
    plus a configurable extra `metrics_lag_s`, never read live;
  * KV events reach the index after `kv_event_delay_s`, can be dropped with probability
    `kv_event_drop_prob`, and gaps are repaired through the snapshot resync path;
  * every proxy<->EPP and proxy<->pod hop costs `rpc_ms`.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from llmd_lite import clock
from llmd_lite.epp.flow_control import FlowController, SaturationConfig
from llmd_lite.epp.kv_index import PreciseKVIndexer
from llmd_lite.epp.server import EndpointPicker
from llmd_lite.predictor.online_predictor import OnlineLatencyPredictor
from llmd_lite.protocol.types import (
    ChatMessage,
    CompletionRequest,
    ExtProcRequestArrival,
    ExtProcResponseComplete,
    GpuProfileName,
    KVEvent,
    KVSnapshot,
    KVTransferParams,
    PodMetrics,
    PodRole,
    PodSpec,
    RouteAction,
    RoutingMode,
)
from llmd_lite.workers.gpu_profiles import GpuProfile, ModelSpec
from llmd_lite.workers.sim_engine import SimWorkerEngine


@dataclass
class PodConfig:
    pod_id: str
    role: PodRole = PodRole.MONOLITHIC
    gpu: GpuProfileName = GpuProfileName.H100_SXM
    model_revision: str = "v1"
    tp_size: int = 1
    dp_size: int = 1
    transport: str = "rdma"
    max_num_seqs: int = 64
    max_batched_tokens: int = 2048
    capacity_blocks: int | None = None
    cpu_capacity_blocks: int | None = None
    hw: GpuProfile | None = None
    model: ModelSpec | None = None
    cpu_write_through: bool = False


@dataclass
class RequestResult:
    request_id: str
    tenant: str
    arrival: float
    shed: bool = False
    status: int = 200
    pod_id: str | None = None
    prefill_pod_id: str | None = None
    e2e_ttft_ms: float = 0.0
    dispatch_ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    total_ms: float = 0.0
    queue_wait_ms: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    hit_tokens: int = 0
    text: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class _LaggedProvider:
    """Metrics provider that returns what the pod looked like `lag_s` ago."""

    def __init__(self, engine: SimWorkerEngine, lag_s: float) -> None:
        self.engine = engine
        self.lag_s = lag_s
        self._history: list[tuple[float, PodMetrics]] = []

    def record(self) -> None:
        self._history.append((clock.now(), self.engine.get_metrics()))
        cutoff = clock.now() - self.lag_s - 1.0
        while len(self._history) > 2 and self._history[1][0] < cutoff:
            self._history.pop(0)

    def get_metrics(self) -> PodMetrics:
        if self.lag_s <= 0:
            return self.engine.get_metrics()
        target = clock.now() - self.lag_s
        best = self._history[0][1] if self._history else self.engine.get_metrics()
        for t, m in self._history:
            if t <= target:
                best = m
            else:
                break
        return best.model_copy()


def make_epp(
    *,
    routing_mode: RoutingMode = RoutingMode.MONOLITHIC,
    saturation: SaturationConfig | None = None,
    **kwargs: Any,
) -> EndpointPicker:
    """An EndpointPicker configured for in-process simulation (no ZMQ, no threads)."""
    kwargs.setdefault("kv_index", PreciseKVIndexer(enable_zmq=False))
    # Synchronous training (no threads on a virtual clock); refit every 100 observations.
    kwargs.setdefault("predictor", OnlineLatencyPredictor(background_training=False, retrain_every=100))
    kwargs.setdefault("flow_controller", FlowController(saturation or SaturationConfig()))
    return EndpointPicker(routing_mode=routing_mode, **kwargs)


class SimCluster:
    def __init__(
        self,
        epp: EndpointPicker,
        *,
        scrape_interval_s: float = 0.05,
        metrics_lag_s: float = 0.0,
        kv_event_delay_s: float = 0.002,
        kv_event_drop_prob: float = 0.0,
        rpc_ms: float = 0.5,
        seed: int = 0,
    ) -> None:
        self.epp = epp
        self.epp.data_layer.scrape_interval_s = scrape_interval_s
        self.metrics_lag_s = metrics_lag_s
        self.kv_event_delay_s = kv_event_delay_s
        self.kv_event_drop_prob = kv_event_drop_prob
        self.rpc_s = rpc_ms / 1000.0
        self.rng = random.Random(seed)
        self.engines: dict[str, SimWorkerEngine] = {}
        self.providers: dict[str, _LaggedProvider] = {}
        self.warming: dict[str, float] = {}
        self.results: list[RequestResult] = []
        self._tasks: set[asyncio.Task[Any]] = set()
        self._recorder: asyncio.Task[None] | None = None
        if isinstance(epp.kv_index, PreciseKVIndexer):
            epp.kv_index.snapshot_fetcher = self._snapshot

    async def _snapshot(self, spec: PodSpec) -> KVSnapshot | None:
        await asyncio.sleep(self.rpc_s)
        eng = self.engines.get(spec.pod_id)
        return eng.kv_snapshot() if eng is not None else None

    def _deliver(self, event: KVEvent) -> None:
        if self.kv_event_drop_prob and self.rng.random() < self.kv_event_drop_prob:
            return
        asyncio.get_running_loop().call_later(self.kv_event_delay_s, self.epp.kv_index.apply_event, event)

    def _build(self, cfg: PodConfig) -> SimWorkerEngine:
        spec = PodSpec(
            pod_id=cfg.pod_id,
            url=f"sim://{cfg.pod_id}",
            role=cfg.role,
            gpu_profile=cfg.gpu,
            tp_size=cfg.tp_size,
            dp_size=cfg.dp_size,
            model_revision=cfg.model_revision,
            transport=cfg.transport,
        )
        eng = SimWorkerEngine(
            spec,
            gpu_capacity_blocks=cfg.capacity_blocks,
            cpu_capacity_blocks=cfg.cpu_capacity_blocks,
            max_num_seqs=cfg.max_num_seqs,
            max_batched_tokens=cfg.max_batched_tokens,
            time_scale=1.0,
            bind_zmq=False,
            hw=cfg.hw,
            model=cfg.model,
            processor=self.epp.prompt_processor,
            cpu_write_through=cfg.cpu_write_through,
        )
        eng.publisher.add_local_listener(self._deliver)
        eng.peer_lookup = lambda url: self.engines.get(url.removeprefix("sim://"))
        return eng

    def add_pod(self, cfg: PodConfig, *, warmup_s: float = 0.0) -> None:
        """Provision a pod; it becomes visible to the EPP (ready) after `warmup_s`."""
        eng = self._build(cfg)
        self.engines[cfg.pod_id] = eng
        provider = _LaggedProvider(eng, self.metrics_lag_s)
        self.providers[cfg.pod_id] = provider
        if warmup_s <= 0:
            self.epp.register_pod(eng.spec, local_engine=provider)
            return
        self.warming[cfg.pod_id] = clock.now() + warmup_s

        def _ready() -> None:
            if cfg.pod_id in self.warming:
                del self.warming[cfg.pod_id]
                self.epp.register_pod(eng.spec, local_engine=provider)

        asyncio.get_running_loop().call_later(warmup_s, _ready)

    def remove_pod(self, pod_id: str) -> None:
        """Stop routing to the pod immediately; in-flight requests finish (drain)."""
        self.warming.pop(pod_id, None)
        if self.epp.data_layer.get_snapshot(pod_id) is not None:
            self.epp.unregister_pod(pod_id)
        self.engines.pop(pod_id, None)
        self.providers.pop(pod_id, None)

    @property
    def ready_pods(self) -> int:
        return len(self.epp.data_layer.list_snapshots())

    @property
    def provisioned_pods(self) -> int:
        return self.ready_pods + len(self.warming)

    async def start(self) -> None:
        self.epp.start()

        async def _record() -> None:
            while True:
                for p in list(self.providers.values()):
                    p.record()
                await asyncio.sleep(max(0.01, self.epp.data_layer.scrape_interval_s / 2))

        if self.metrics_lag_s > 0:
            self._recorder = asyncio.get_running_loop().create_task(_record())
        await asyncio.sleep(self.epp.data_layer.scrape_interval_s * 1.5)

    async def stop(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        if self._recorder is not None:
            self._recorder.cancel()
        await self.epp.stop()
        for eng in list(self.engines.values()):
            for r in eng.ranks:
                await r.stop()

    # ------------------------------------------------------------------ requests

    def spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def drain(self, timeout_s: float = 3600.0) -> None:
        deadline = clock.now() + timeout_s
        while self._tasks and clock.now() < deadline:
            await asyncio.sleep(0.5)

    async def _run_on(
        self, eng: SimWorkerEngine, req: CompletionRequest, on_token: Callable[[float, str], None]
    ) -> tuple[Any, KVTransferParams | None]:
        last = None
        params = None
        async for chunk in eng.generate_stream(req):
            on_token(clock.now(), chunk.text)
            last = chunk
            if chunk.kv_transfer_params is not None:
                params = chunk.kv_transfer_params
        return last, params

    async def request(
        self,
        *,
        prompt: str = "",
        messages: list[ChatMessage] | None = None,
        max_tokens: int = 64,
        tenant: str = "default",
        objective: str = "standard",
        session_id: str | None = None,
        slo_ttft_ms: float | None = None,
        slo_tpot_ms: float | None = None,
        model_revision: str | None = None,
        request_id: str | None = None,
    ) -> RequestResult:
        arrival = clock.now()
        rid = request_id or f"r{len(self.results)}-{self.rng.randrange(1 << 30)}"
        res = RequestResult(request_id=rid, tenant=tenant, arrival=arrival)
        self.results.append(res)
        await asyncio.sleep(self.rpc_s)
        decision = await self.epp.on_request_arrival(
            ExtProcRequestArrival(
                request_id=rid,
                prompt=prompt,
                messages=messages,
                max_tokens=max_tokens,
                objective=objective,
                fairness_id=tenant,
                session_id=session_id,
                model_revision=model_revision,
                target_slo_ttft_ms=slo_ttft_ms,
                target_slo_tpot_ms=slo_tpot_ms,
            )
        )
        res.queue_wait_ms = decision.queue_wait_ms
        res.extra["predicted_hit"] = decision.prefix_hit_ratio
        res.extra["p2p"] = bool(decision.p2p_source_pod_id)
        if decision.action == RouteAction.SHED:
            res.shed, res.status = True, decision.http_status
            return res
        dispatch = clock.now()
        times: list[float] = []
        pieces: list[str] = []

        def _tok(t: float, piece: str) -> None:
            times.append(t)
            pieces.append(piece)

        text = self.epp.prompt_processor.render(prompt=prompt, messages=messages)
        res.pod_id = decision.selected_pod_id or decision.decode_pod_id
        res.prefill_pod_id = decision.prefill_pod_id if not decision.skip_prefill else None
        last = None
        try:
            await asyncio.sleep(self.rpc_s)
            if res.prefill_pod_id:
                p_eng = self.engines[res.prefill_pod_id]
                _, params = await self._run_on(
                    p_eng,
                    CompletionRequest(prompt=text, max_tokens=1, do_remote_decode=True, request_id=rid),
                    lambda _t, _p: None,
                )
                await asyncio.sleep(self.rpc_s)
                d_eng = self.engines[res.pod_id or ""]
                last, _ = await self._run_on(
                    d_eng,
                    CompletionRequest(
                        prompt=text,
                        max_tokens=max_tokens,
                        do_remote_prefill=True,
                        kv_transfer_params=params,
                        request_id=rid,
                    ),
                    _tok,
                )
            else:
                eng = self.engines[res.pod_id or ""]
                last, _ = await self._run_on(
                    eng,
                    CompletionRequest(
                        prompt=text,
                        max_tokens=max_tokens,
                        p2p_source_url=decision.p2p_source_url,
                        p2p_block_hashes=decision.p2p_block_hashes,
                        dp_rank_hint=decision.dp_rank_hint,
                        request_id=rid,
                    ),
                    _tok,
                )
        except Exception as exc:  # pod removed mid-flight, prompt too large, ...
            res.status = 500
            res.extra["error"] = repr(exc)
        await asyncio.sleep(self.rpc_s)
        end = clock.now()
        if times:
            first = times[0] + self.rpc_s
            res.e2e_ttft_ms = (first - arrival) * 1000.0
            res.dispatch_ttft_ms = (first - dispatch) * 1000.0
            res.tpot_ms = ((times[-1] - times[0]) * 1000.0 / (len(times) - 1)) if len(times) > 1 else 0.0
            res.output_tokens = len(times)
        res.total_ms = (end - arrival) * 1000.0
        if last is not None:
            res.prompt_tokens = last.prompt_tokens
            res.hit_tokens = last.prompt_tokens - last.uncached_prompt_tokens
            res.extra.update({k: v for k, v in last.metadata.items() if k not in res.extra})
        res.text = "".join(pieces)
        await self.epp.on_response_complete(
            ExtProcResponseComplete(
                request_id=rid,
                pod_id=res.pod_id or "unknown",
                prefill_pod_id=res.prefill_pod_id,
                prompt_tokens=res.prompt_tokens,
                output_tokens=res.output_tokens,
                e2e_ttft_ms=res.e2e_ttft_ms,
                dispatch_ttft_ms=res.dispatch_ttft_ms,
                tpot_ms=res.tpot_ms,
                total_latency_ms=res.total_ms,
                status_code=res.status,
            )
        )
        return res


# ---------------------------------------------------------------------- summaries


def summarize(
    results: list[RequestResult],
    *,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    duration_s: float,
    warmup_s: float = 0.0,
) -> dict[str, float]:
    rs = [r for r in results if r.arrival >= warmup_s]
    ok = [r for r in rs if not r.shed and r.status == 200 and r.output_tokens > 0]
    if not rs:
        return {}
    ttft = np.array([r.e2e_ttft_ms for r in ok]) if ok else np.array([0.0])
    tpot = np.array([r.tpot_ms for r in ok if r.output_tokens > 1]) if ok else np.array([0.0])
    good = [r for r in ok if r.e2e_ttft_ms <= slo_ttft_ms and (r.output_tokens <= 1 or r.tpot_ms <= slo_tpot_ms)]
    prompt = sum(r.prompt_tokens for r in ok)
    return {
        "requests": float(len(rs)),
        "completed": float(len(ok)),
        "shed_frac": sum(1 for r in rs if r.shed) / len(rs),
        "ttft_p50": float(np.percentile(ttft, 50)),
        "ttft_p90": float(np.percentile(ttft, 90)),
        "ttft_p99": float(np.percentile(ttft, 99)),
        "tpot_p50": float(np.percentile(tpot, 50)) if tpot.size else 0.0,
        "tpot_p90": float(np.percentile(tpot, 90)) if tpot.size else 0.0,
        "slo_attainment": len(good) / len(rs),
        "goodput_rps": len(good) / max(1e-9, duration_s - warmup_s),
        "throughput_tok_s": sum(r.output_tokens for r in ok) / max(1e-9, duration_s - warmup_s),
        "prefix_hit_rate": (sum(r.hit_tokens for r in ok) / prompt) if prompt else 0.0,
    }


def mean_std(rows: list[dict[str, float]], key: str) -> tuple[float, float]:
    vals = [r[key] for r in rows if key in r]
    if not vals:
        return 0.0, 0.0
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
