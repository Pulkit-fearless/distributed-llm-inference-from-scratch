"""Endpoint Picker (EPP): coordinator + HTTP RPC server.

The proxy talks to the EPP with two RPCs per request (`/epp/request` on arrival,
`/epp/response` on completion). This is *inspired by* Envoy's ext_proc, not ext_proc itself:
ext_proc is a single bidirectional gRPC stream per request, so request and response phases
share one lifetime. With two independent calls a completion can be lost, which is why every
admission is a lease with a TTL (epp/flow_control.py).
"""

from __future__ import annotations

from collections import deque
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI

from llmd_lite import clock
from llmd_lite.epp.data_layer import DataLayer
from llmd_lite.epp.disagg import DisaggDecider, DisaggProfileHandler
from llmd_lite.epp.flow_control import FlowController, SaturationConfig
from llmd_lite.epp.kv_index import KVIndexBase, PreciseKVIndexer
from llmd_lite.epp.scorers import (
    CapacityFilter,
    DPRankScorer,
    HealthyPodFilter,
    KVUtilScorer,
    LatencyScorer,
    MaxScorePicker,
    NoHitLRUScorer,
    PodPicker,
    PrefixCacheScorer,
    QueueDepthScorer,
    RevisionLockstepFilter,
    SchedulerPipeline,
    SchedulingContext,
    SessionAffinityScorer,
    WeightedScorer,
)
from llmd_lite.predictor.online_predictor import LatencyFeatures, OnlineLatencyPredictor
from llmd_lite.protocol.prompt import PromptProcessor
from llmd_lite.protocol.types import (
    HEADER_P2P_SOURCE_POD,
    HEADER_P2P_SOURCE_URL,
    ExtProcRequestArrival,
    ExtProcResponseComplete,
    ExtProcRouteDecision,
    KVSnapshot,
    PodRole,
    PodSnapshot,
    PodSpec,
    RouteAction,
    RoutingMode,
)


class EndpointPicker:
    """Combines DataLayer, KV index, flow control, predictor and the scheduling pipelines."""

    def __init__(
        self,
        *,
        data_layer: DataLayer | None = None,
        kv_index: KVIndexBase | None = None,
        flow_controller: FlowController | None = None,
        predictor: OnlineLatencyPredictor | None = None,
        pipeline: SchedulerPipeline | None = None,
        disagg_handler: DisaggProfileHandler | None = None,
        routing_mode: RoutingMode = RoutingMode.MONOLITHIC,
        enable_p2p_spillover: bool = False,
        picker: PodPicker | None = None,
        prompt_processor: PromptProcessor | None = None,
        signal_window_s: float = 60.0,
    ) -> None:
        self.data_layer = data_layer or DataLayer()
        self.prompt_processor = prompt_processor or PromptProcessor()
        self._http: httpx.AsyncClient | None = None
        self.kv_index = kv_index or PreciseKVIndexer(snapshot_fetcher=self._http_snapshot)
        self.flow_controller = flow_controller or FlowController(SaturationConfig())
        self.flow_controller.pods_provider = self.snapshots
        self.predictor = predictor or OnlineLatencyPredictor()
        self.routing_mode = routing_mode
        self.enable_p2p_spillover = enable_p2p_spillover
        self.signal_window_s = signal_window_s

        self.data_layer.add_discovery_hooks(
            on_register=self.kv_index.discover_pod,
            on_remove=self.kv_index.forget_pod,
            on_scraped=lambda pod_id, m: self.kv_index.observe_scraped_seq(pod_id, m.kv_events_seq),
        )

        self.session_scorer = SessionAffinityScorer()
        self.no_hit_lru = NoHitLRUScorer(self.kv_index)

        # Default profile = "llmd-lite" (epp/profiles.py): llm-d's default scorers/weights
        # (prefix 3, queue 2, kv-util 2) plus this project's extra signals. See experiments/07.
        self.pipeline = pipeline or SchedulerPipeline(
            filters=[HealthyPodFilter(), CapacityFilter(), RevisionLockstepFilter()],
            scorers=[
                WeightedScorer(PrefixCacheScorer(self.kv_index), weight=3.0),
                WeightedScorer(QueueDepthScorer(), weight=2.0),
                WeightedScorer(KVUtilScorer(), weight=2.0),
                WeightedScorer(LatencyScorer(self.predictor, kv_index=self.kv_index), weight=1.0),
                WeightedScorer(self.no_hit_lru, weight=0.5),
                WeightedScorer(DPRankScorer(), weight=1.0),
            ],
            picker=picker or MaxScorePicker(),
        )

        if disagg_handler is not None:
            self.disagg_handler = disagg_handler
        else:
            decode_pipe = SchedulerPipeline(
                filters=[HealthyPodFilter(), CapacityFilter()],
                scorers=[
                    WeightedScorer(PrefixCacheScorer(self.kv_index), weight=3.0),
                    WeightedScorer(QueueDepthScorer(), weight=2.0),
                    WeightedScorer(KVUtilScorer(), weight=2.0),
                ],
                picker=picker or MaxScorePicker(),
            )
            prefill_pipe = SchedulerPipeline(
                filters=[HealthyPodFilter(), CapacityFilter()],
                scorers=[
                    WeightedScorer(PrefixCacheScorer(self.kv_index), weight=3.0),
                    WeightedScorer(QueueDepthScorer(), weight=2.0),
                    WeightedScorer(KVUtilScorer(), weight=2.0),
                ],
                picker=picker or MaxScorePicker(),
            )
            self.disagg_handler = DisaggProfileHandler(
                decode_pipeline=decode_pipe,
                prefill_pipeline=prefill_pipe,
                kv_index=self.kv_index,
                decider=DisaggDecider(),
            )

        # Pool-level signals for the autoscaler: (t, e2e_ttft_ms, tpot_ms) and arrival times.
        self._completions: deque[tuple[float, float, float]] = deque(maxlen=20_000)
        self._arrivals: deque[float] = deque(maxlen=50_000)

    # ------------------------------------------------------------------ pods

    def snapshots(self) -> list[PodSnapshot]:
        """Scraped snapshots overlaid with this EPP's lease-derived in-flight counts."""
        counts = self.flow_controller.pod_in_flight()
        return [
            s.model_copy(update={"in_flight": counts.get(s.pod_id, 0)})
            for s in self.data_layer.list_snapshots()
        ]

    def start(self) -> None:
        self.data_layer.start_polling()
        self.kv_index.start()
        self.flow_controller.start()

    async def stop(self) -> None:
        await self.flow_controller.stop()
        await self.data_layer.stop_polling()
        await self.kv_index.stop()
        await self.predictor.wait_idle()
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def _http_snapshot(self, spec: PodSpec) -> KVSnapshot | None:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=2.0)
        resp = await self._http.get(f"{spec.url.rstrip('/')}/kv/snapshot")
        if resp.status_code != 200:
            return None
        return KVSnapshot.model_validate(resp.json())

    def register_pod(self, spec: PodSpec, *, local_engine: Any = None, oracle: bool = False) -> None:
        self.data_layer.register_pod(spec, local_engine=local_engine, oracle=oracle)

    def unregister_pod(self, pod_id: str) -> None:
        self.data_layer.unregister_pod(pod_id)

    # ------------------------------------------------------------------ request phase

    async def on_request_arrival(self, req: ExtProcRequestArrival) -> ExtProcRouteDecision:
        """Prepare once -> flow-control gate -> filter/score/pick -> lease bookkeeping."""
        self._arrivals.append(clock.now())
        if not self.data_layer.list_snapshots():
            return ExtProcRouteDecision(
                request_id=req.request_id,
                action=RouteAction.SHED,
                mode=self.routing_mode,
                reason="no pods registered",
                http_status=503,
            )

        prompt = self.prompt_processor.prepare(prompt=req.prompt, messages=req.messages)
        ctx = SchedulingContext(request=req, prompt=prompt)
        cost = float(prompt.num_tokens + req.max_tokens)

        gate = await self.flow_controller.acquire(req, cost=cost)
        if not gate.admitted:
            return ExtProcRouteDecision(
                request_id=req.request_id,
                action=RouteAction.SHED,
                mode=self.routing_mode,
                queue_wait_ms=gate.queue_wait_ms,
                reason=gate.reason,
                http_status=429,
            )

        try:
            pods = self.snapshots()
            decision = self._route(ctx, pods, gate.queue_wait_ms, gate.reason)
        except BaseException:
            self.flow_controller.release(req.request_id)
            raise
        if decision.action == RouteAction.SHED:
            self.flow_controller.release(req.request_id)
            return decision
        self._record_dispatch(ctx, decision, pods)
        decision.lease_ttl_s = self.flow_controller.config.lease_ttl_s
        return decision

    def _is_pd(self, pods: list[PodSnapshot]) -> bool:
        has_pd_roles = any(p.spec.role in (PodRole.PREFILL, PodRole.DECODE) for p in pods)
        return self.routing_mode == RoutingMode.PD_DISAGG or (
            has_pd_roles and not any(p.spec.role == PodRole.MONOLITHIC for p in pods)
        )

    def _route(
        self, ctx: SchedulingContext, pods: list[PodSnapshot], queue_wait_ms: float, reason: str
    ) -> ExtProcRouteDecision:
        req = ctx.request
        if self._is_pd(pods):
            return self.disagg_handler.route(ctx, pods, queue_wait_ms=queue_wait_ms)

        sched = self.pipeline.schedule(pods, ctx)
        if sched is None:
            return ExtProcRouteDecision(
                request_id=req.request_id,
                action=RouteAction.SHED,
                mode=RoutingMode.MONOLITHIC,
                queue_wait_ms=queue_wait_ms,
                reason="all pods filtered out",
                http_status=503,
            )
        chosen = sched.pod
        match = ctx.prefix_matches.get(chosen.pod_id)
        pred = ctx.predictions.get(chosen.pod_id)

        p2p_pod_id: str | None = None
        p2p_url: str | None = None
        p2p_blocks: list[str] = []
        routing_headers: dict[str, str] = {}
        if self.enable_p2p_spillover:
            ns = chosen.kv_namespace
            candidates = {
                p.pod_id: p.spec.url
                for p in pods
                if p.metrics.healthy and p.kv_namespace == ns and p.pod_id != chosen.pod_id
            }
            p2p_pod_id, p2p_url, p2p_blocks = self.kv_index.find_p2p_source(
                chosen.pod_id, ctx.prompt, ns, candidates
            )
            if p2p_pod_id and p2p_url:
                routing_headers[HEADER_P2P_SOURCE_POD] = p2p_pod_id
                routing_headers[HEADER_P2P_SOURCE_URL] = p2p_url

        return ExtProcRouteDecision(
            request_id=req.request_id,
            action=RouteAction.ROUTE,
            mode=RoutingMode.MONOLITHIC,
            target_url=chosen.spec.url,
            selected_pod_id=chosen.pod_id,
            p2p_source_pod_id=p2p_pod_id,
            p2p_source_url=p2p_url,
            p2p_block_hashes=p2p_blocks,
            dp_rank_hint=ctx.selected_dp_ranks.get(chosen.pod_id),
            routing_headers=routing_headers,
            queue_wait_ms=queue_wait_ms,
            score_breakdown=sched.total_scores,
            predicted_ttft_ms=pred.ttft_ms if pred else None,
            predicted_tpot_ms=pred.tpot_ms if pred else None,
            prefix_hit_ratio=match.hit_ratio if match else 0.0,
            reason=reason,
        )

    def _record_dispatch(
        self, ctx: SchedulingContext, decision: ExtProcRouteDecision, pods: list[PodSnapshot]
    ) -> None:
        by_id = {p.pod_id: p for p in pods}
        target_id = decision.selected_pod_id or decision.decode_pod_id
        touched = tuple(
            dict.fromkeys(pid for pid in (target_id, decision.prefill_pod_id) if pid)
        )
        for pid in touched:
            snap = by_id.get(pid)
            if snap is not None:
                self.kv_index.record_routed(pid, ctx.prompt, snap.kv_namespace)
        if target_id:
            self.session_scorer.record_session(ctx.request.session_id, target_id)
            self.no_hit_lru.record_used(target_id)

        snap = by_id.get(target_id or "")
        meta: dict[str, Any] = {}
        if snap is not None:
            hit = ctx.prefix_matches.get(snap.pod_id)
            hit_ratio = hit.hit_ratio if hit else 0.0
            meta["features"] = LatencyFeatures(
                prompt_tokens=ctx.prompt_tokens,
                uncached_prompt_tokens=max(1, int(ctx.prompt_tokens * (1.0 - hit_ratio))),
                prefix_hit_ratio=hit_ratio,
                max_tokens=ctx.request.max_tokens,
                running_reqs=snap.metrics.num_requests_running,
                waiting_reqs=snap.effective_waiting,
                gpu_kv_util=snap.metrics.gpu_cache_usage_perc,
                active_tokens=snap.metrics.active_tokens,
                gpu_profile=snap.spec.gpu_profile,
                tp_size=snap.spec.tp_size,
            )
        self.flow_controller.attach(ctx.request.request_id, pods=touched, meta=meta)

    # ------------------------------------------------------------------ response phase

    async def on_response_complete(self, completion: ExtProcResponseComplete) -> dict[str, Any]:
        """Release the lease (idempotent) and learn from proxy-measured latencies."""
        lease = self.flow_controller.release(completion.request_id)
        if completion.status_code == 200 and completion.e2e_ttft_ms > 0:
            self._completions.append((clock.now(), completion.e2e_ttft_ms, completion.tpot_ms))
            feats = lease.meta.get("features") if lease is not None else None
            if feats is not None and completion.dispatch_ttft_ms > 0:
                self.predictor.observe(feats, completion.dispatch_ttft_ms, completion.tpot_ms)
        return {"status": "ok", "released": lease is not None, "in_flight": self.flow_controller.in_flight_count}

    # ------------------------------------------------------------------ signals

    def scaling_signals(self, window_s: float | None = None) -> dict[str, float]:
        """Pool-level signals measured where the client sees them (proxy) and at the gate."""
        now = clock.now()
        w = window_s or self.signal_window_s
        recent = [(t, a, b) for t, a, b in self._completions if t >= now - w]
        ttfts = [a for _, a, _ in recent]
        tpots = [b for _, _, b in recent if b > 0]
        arrivals = sum(1 for t in self._arrivals if t >= now - w)
        waits = list(self.flow_controller.queue_wait_samples_ms)
        return {
            "p90_e2e_ttft_ms": float(np.percentile(ttfts, 90)) if ttfts else 0.0,
            "p90_tpot_ms": float(np.percentile(tpots, 90)) if tpots else 0.0,
            "arrival_rate_rps": arrivals / w,
            "queued": float(self.flow_controller.queued_count),
            "in_flight": float(self.flow_controller.in_flight_count),
            "avg_queue_wait_ms": float(np.mean(waits)) if waits else 0.0,
            "saturation": self.flow_controller.saturation(),
            "completions": float(len(recent)),
        }

    def status(self) -> dict[str, Any]:
        return {
            "routing_mode": self.routing_mode.value,
            "pods": [
                {"spec": p.spec.model_dump(), "metrics": p.metrics.model_dump(), "in_flight": p.in_flight}
                for p in self.snapshots()
            ],
            "flow_control": self.flow_controller.stats(),
            "predictor": self.predictor.stats(),
            "signals": self.scaling_signals(),
        }


def create_epp_app(epp: EndpointPicker | None = None) -> FastAPI:
    """Create the EPP HTTP/JSON RPC server (ext_proc-inspired; see module docstring)."""
    picker = epp or EndpointPicker()
    app = FastAPI(title="llmd-lite Endpoint Picker (EPP)")
    app.state.epp = picker

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/epp/request", response_model=ExtProcRouteDecision)
    async def epp_request(req: ExtProcRequestArrival) -> ExtProcRouteDecision:
        return await picker.on_request_arrival(req)

    @app.post("/epp/response")
    async def epp_response(completion: ExtProcResponseComplete) -> dict[str, Any]:
        return await picker.on_response_complete(completion)

    @app.get("/epp/signals")
    async def epp_signals() -> dict[str, float]:
        return picker.scaling_signals()

    @app.post("/admin/pods")
    async def register_pod(spec: PodSpec) -> dict[str, Any]:
        picker.register_pod(spec)
        return {"registered": spec.pod_id}

    @app.delete("/admin/pods/{pod_id}")
    async def unregister_pod(pod_id: str) -> dict[str, Any]:
        picker.unregister_pod(pod_id)
        return {"unregistered": pod_id}

    @app.get("/admin/status")
    async def admin_status() -> dict[str, Any]:
        return picker.status()

    return app
