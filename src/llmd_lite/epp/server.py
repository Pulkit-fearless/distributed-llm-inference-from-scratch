"""Milestone 1-6: Endpoint Picker (EPP) Coordinator and HTTP `ext-proc` RPC Server."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI

from llmd_lite.epp.data_layer import DataLayer
from llmd_lite.epp.disagg import DisaggDecider, DisaggProfileHandler
from llmd_lite.epp.flow_control import FlowController, SaturationConfig
from llmd_lite.epp.kv_index import KVIndexBase, PreciseKVIndexer
from llmd_lite.epp.scorers import (
    CapacityFilter,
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
    SessionAffinityScorer,
    TokenLoadScorer,
    WeightedScorer,
    WideEPRankScorer,
)
from llmd_lite.predictor.online_predictor import LatencyFeatures, OnlineLatencyPredictor
from llmd_lite.protocol.types import (
    HEADER_P2P_SOURCE_POD,
    HEADER_P2P_SOURCE_URL,
    ExtProcRequestArrival,
    ExtProcResponseComplete,
    ExtProcRouteDecision,
    PodRole,
    PodSpec,
    RouteAction,
    RoutingMode,
)


class EndpointPicker:
    """Central `llm-d` Endpoint Picker combining DataLayer, KVIndex, FlowControl, Predictor & Routing."""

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
        enable_p2p_spillover: bool = True,
        picker: PodPicker | None = None,
    ) -> None:
        self.data_layer = data_layer or DataLayer()
        self.kv_index = kv_index or PreciseKVIndexer()
        self.flow_controller = flow_controller or FlowController(SaturationConfig())
        self.predictor = predictor or OnlineLatencyPredictor()
        self.routing_mode = routing_mode
        self.enable_p2p_spillover = enable_p2p_spillover

        # Wire Pod Discovery -> PreciseKVIndexer ZMQ SUB auto-connect
        if isinstance(self.kv_index, PreciseKVIndexer):
            self.data_layer.add_discovery_hooks(
                on_register=self.kv_index.discover_pod,
                on_remove=self.kv_index.forget_pod,
            )

        self.session_scorer = SessionAffinityScorer()
        self.no_hit_lru = NoHitLRUScorer()

        if pipeline is not None:
            self.pipeline = pipeline
        else:
            self.pipeline = SchedulerPipeline(
                filters=[HealthyPodFilter(), CapacityFilter(), RevisionLockstepFilter()],
                scorers=[
                    WeightedScorer(PrefixCacheScorer(self.kv_index), weight=2.0),
                    WeightedScorer(QueueDepthScorer(), weight=1.5),
                    WeightedScorer(KVUtilScorer(), weight=1.0),
                    WeightedScorer(TokenLoadScorer(), weight=0.8),
                    WeightedScorer(LatencyScorer(self.predictor, kv_index=self.kv_index), weight=1.2),
                    WeightedScorer(self.session_scorer, weight=1.0),
                    WeightedScorer(self.no_hit_lru, weight=0.6),
                    WeightedScorer(WideEPRankScorer(), weight=0.5),
                ],
                picker=picker or MaxScorePicker(),
            )

        if disagg_handler is not None:
            self.disagg_handler = disagg_handler
        else:
            decode_pipe = SchedulerPipeline(
                filters=[HealthyPodFilter(), CapacityFilter()],
                scorers=[
                    WeightedScorer(PrefixCacheScorer(self.kv_index), weight=2.0),
                    WeightedScorer(QueueDepthScorer(), weight=1.5),
                    WeightedScorer(KVUtilScorer(), weight=1.5),
                    WeightedScorer(LatencyScorer(self.predictor, kv_index=self.kv_index), weight=1.0),
                ],
                picker=picker or MaxScorePicker(),
            )
            prefill_pipe = SchedulerPipeline(
                filters=[HealthyPodFilter(), CapacityFilter()],
                scorers=[
                    WeightedScorer(PrefixCacheScorer(self.kv_index), weight=2.5),
                    WeightedScorer(QueueDepthScorer(), weight=1.5),
                    WeightedScorer(TokenLoadScorer(), weight=1.0),
                    WeightedScorer(LatencyScorer(self.predictor, kv_index=self.kv_index), weight=1.0),
                ],
                picker=picker or MaxScorePicker(),
            )
            self.disagg_handler = DisaggProfileHandler(
                decode_pipeline=decode_pipe,
                prefill_pipeline=prefill_pipe,
                kv_index=self.kv_index,
                decider=DisaggDecider(),
            )

        # Remember request dispatch features for online predictor updates on completion
        self._in_flight_meta: dict[str, dict[str, Any]] = {}
        # Optimistic per-pod in-flight counter bridges `/metrics` scrape lag on simultaneous bursts
        self._pod_in_flight: dict[str, int] = {}

    def _snapshots_with_inflight(self) -> list[Any]:
        snaps = self.data_layer.list_snapshots()
        enriched = []
        for s in snaps:
            opt = self._pod_in_flight.get(s.pod_id, 0)
            if opt > s.metrics.num_requests_running:
                copy = s.model_copy(deep=True)
                copy.metrics.num_requests_running = opt
                enriched.append(copy)
            else:
                enriched.append(s)
        return enriched

    def start(self) -> None:
        self.data_layer.start_polling()
        if isinstance(self.kv_index, PreciseKVIndexer):
            self.kv_index.start()

    async def stop(self) -> None:
        await self.data_layer.stop_polling()
        if isinstance(self.kv_index, PreciseKVIndexer):
            await self.kv_index.stop()

    def register_pod(self, spec: PodSpec, *, local_engine: Any = None) -> None:
        self.data_layer.register_pod(spec, local_engine=local_engine)

    def unregister_pod(self, pod_id: str) -> None:
        self.data_layer.unregister_pod(pod_id)

    async def on_request_arrival(self, req: ExtProcRequestArrival) -> ExtProcRouteDecision:
        """ext-proc Request Phase: Flow Control Gate -> Filter -> Score -> Pick -> Speculative Index."""
        pods = self.data_layer.list_snapshots()
        if not pods:
            return ExtProcRouteDecision(
                request_id=req.request_id,
                action=RouteAction.SHED,
                mode=self.routing_mode,
                reason="no pods registered",
                http_status=503,
            )

        admitted, queue_wait_ms, gate_reason = await self.flow_controller.acquire(req, pods)
        if not admitted:
            return ExtProcRouteDecision(
                request_id=req.request_id,
                action=RouteAction.SHED,
                mode=self.routing_mode,
                queue_wait_ms=queue_wait_ms,
                reason=gate_reason,
                http_status=429,
            )

        # Refresh snapshots after waiting in queue (with optimistic in-flight overlay)
        pods = self._snapshots_with_inflight()

        # Auto-detect P/D mode if configured or if only PREFILL/DECODE pods exist
        has_pd_roles = any(p.spec.role in (PodRole.PREFILL, PodRole.DECODE) for p in pods)
        if self.routing_mode == RoutingMode.PD_DISAGG or (
            has_pd_roles and not any(p.spec.role == PodRole.MONOLITHIC for p in pods)
        ):
            decision = self.disagg_handler.route(req, pods, queue_wait_ms=queue_wait_ms)
            if decision.action == RouteAction.SHED:
                self.flow_controller.release(req.request_id, pods)
                return decision

            if decision.prefill_pod_id:
                self.kv_index.record_routed(decision.prefill_pod_id, req.prompt)
            if decision.decode_pod_id:
                self.kv_index.record_routed(decision.decode_pod_id, req.prompt)
                self.session_scorer.record_session(req.session_id, decision.decode_pod_id)
                self.no_hit_lru.record_used(decision.decode_pod_id)
            self._record_dispatch_meta(req, decision, pods)
            return decision

        # Monolithic / Wide-EP routing
        sched = self.pipeline.schedule(pods, req)
        if sched is None:
            self.flow_controller.release(req.request_id, pods)
            return ExtProcRouteDecision(
                request_id=req.request_id,
                action=RouteAction.SHED,
                mode=RoutingMode.MONOLITHIC,
                queue_wait_ms=queue_wait_ms,
                reason="all pods filtered out",
                http_status=503,
            )

        chosen = sched.pod
        match = sched.context.prefix_matches.get(chosen.pod_id)
        pred = sched.context.predictions.get(chosen.pod_id)
        dp_rank = sched.context.selected_dp_ranks.get(chosen.pod_id)

        # Milestone 3: CPU-to-CPU P2P spillover lookup when chosen pod misses blocks held by a peer
        p2p_pod_id: str | None = None
        p2p_url: str | None = None
        p2p_blocks: list[str] = []
        routing_headers: dict[str, str] = {}
        if self.enable_p2p_spillover:
            pod_urls = {p.pod_id: p.spec.url for p in pods if p.metrics.healthy}
            p2p_pod_id, p2p_url, p2p_blocks = self.kv_index.find_p2p_source(
                chosen.pod_id, req.prompt, pod_urls
            )
            if p2p_pod_id and p2p_url:
                routing_headers[HEADER_P2P_SOURCE_POD] = p2p_pod_id
                routing_headers[HEADER_P2P_SOURCE_URL] = p2p_url

        # Update speculative index & affinity/LRU trackers
        self.kv_index.record_routed(chosen.pod_id, req.prompt)
        self.session_scorer.record_session(req.session_id, chosen.pod_id)
        self.no_hit_lru.record_used(chosen.pod_id)

        decision = ExtProcRouteDecision(
            request_id=req.request_id,
            action=RouteAction.ROUTE,
            mode=RoutingMode.MONOLITHIC,
            target_url=chosen.spec.url,
            selected_pod_id=chosen.pod_id,
            p2p_source_pod_id=p2p_pod_id,
            p2p_source_url=p2p_url,
            p2p_block_hashes=p2p_blocks,
            dp_rank_hint=dp_rank,
            routing_headers=routing_headers,
            queue_wait_ms=queue_wait_ms,
            score_breakdown=sched.total_scores,
            predicted_ttft_ms=pred.ttft_ms if pred else None,
            predicted_tpot_ms=pred.tpot_ms if pred else None,
            prefix_hit_ratio=match.hit_ratio if match else 0.0,
            reason=gate_reason,
        )
        self._record_dispatch_meta(req, decision, pods)
        return decision

    def _record_dispatch_meta(
        self,
        req: ExtProcRequestArrival,
        decision: ExtProcRouteDecision,
        pods: list[Any],
    ) -> None:
        target_id = decision.selected_pod_id or decision.decode_pod_id
        if target_id:
            self._pod_in_flight[target_id] = self._pod_in_flight.get(target_id, 0) + 1
        if decision.prefill_pod_id and decision.prefill_pod_id != target_id:
            self._pod_in_flight[decision.prefill_pod_id] = (
                self._pod_in_flight.get(decision.prefill_pod_id, 0) + 1
            )
        snap = next((p for p in pods if p.pod_id == target_id), None)
        if snap is not None:
            self._in_flight_meta[req.request_id] = {
                "target_pod_id": target_id,
                "prefill_pod_id": decision.prefill_pod_id,
                "max_tokens": req.max_tokens,
                "running_reqs": snap.metrics.num_requests_running,
                "waiting_reqs": snap.metrics.num_requests_waiting,
                "gpu_kv_util": snap.metrics.gpu_cache_usage_perc,
                "active_tokens": snap.metrics.active_tokens,
                "gpu_profile": snap.spec.gpu_profile,
                "tp_size": snap.spec.tp_size,
            }

    async def on_response_complete(self, completion: ExtProcResponseComplete) -> dict[str, Any]:
        """ext-proc Response Phase: release FlowControl slot & train OnlineLatencyPredictor."""
        meta = self._in_flight_meta.pop(completion.request_id, None)
        target_id = (meta.get("target_pod_id") if meta else None) or completion.pod_id
        if target_id and target_id in self._pod_in_flight:
            self._pod_in_flight[target_id] = max(0, self._pod_in_flight[target_id] - 1)
        prefill_id = (meta.get("prefill_pod_id") if meta else None) or completion.prefill_pod_id
        if prefill_id and prefill_id != target_id and prefill_id in self._pod_in_flight:
            self._pod_in_flight[prefill_id] = max(0, self._pod_in_flight[prefill_id] - 1)

        pods = self._snapshots_with_inflight()
        self.flow_controller.release(completion.request_id, pods)
        if completion.status_code == 200 and completion.ttft_ms > 0:
            feats = LatencyFeatures(
                prompt_tokens=max(1, completion.prompt_tokens),
                uncached_prompt_tokens=max(
                    1,
                    completion.uncached_prompt_tokens
                    or int(completion.prompt_tokens * (1.0 - completion.prefix_hit_ratio)),
                ),
                prefix_hit_ratio=completion.prefix_hit_ratio,
                max_tokens=meta["max_tokens"] if meta else max(1, completion.output_tokens),
                running_reqs=(
                    meta["running_reqs"] if meta else completion.running_reqs_at_dispatch
                ),
                waiting_reqs=(
                    meta["waiting_reqs"] if meta else completion.waiting_reqs_at_dispatch
                ),
                gpu_kv_util=(
                    meta["gpu_kv_util"] if meta else completion.gpu_kv_util_at_dispatch
                ),
                active_tokens=(
                    meta["active_tokens"] if meta else completion.active_tokens_at_dispatch
                ),
                gpu_profile=meta["gpu_profile"] if meta else completion.gpu_profile,
                tp_size=meta["tp_size"] if meta else completion.tp_size,
            )
            self.predictor.observe(feats, completion.ttft_ms, completion.tpot_ms)

        return {"status": "ok", "in_flight": self.flow_controller.in_flight_count}

    def status(self) -> dict[str, Any]:
        return {
            "routing_mode": self.routing_mode.value,
            "pods": [
                {
                    "spec": p.spec.model_dump(),
                    "metrics": p.metrics.model_dump(),
                }
                for p in self.data_layer.list_snapshots()
            ],
            "flow_control": self.flow_controller.stats(),
            "predictor": self.predictor.stats(),
        }


def create_epp_app(epp: EndpointPicker | None = None) -> FastAPI:
    """Create the decoupled EPP HTTP/JSON `ext-proc` RPC server."""
    picker = epp or EndpointPicker()
    app = FastAPI(title="llmd-lite Endpoint Picker (EPP)")
    app.state.epp = picker

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ext-proc/request", response_model=ExtProcRouteDecision)
    async def ext_proc_request(req: ExtProcRequestArrival) -> ExtProcRouteDecision:
        return await picker.on_request_arrival(req)

    @app.post("/ext-proc/response")
    async def ext_proc_response(completion: ExtProcResponseComplete) -> dict[str, Any]:
        return await picker.on_response_complete(completion)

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
