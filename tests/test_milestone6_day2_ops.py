"""Milestone 6 tests: SLO Autoscaler, DisaggregatedSet Lockstep Rollout, /v1/batches & Wide-EP."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from llmd_lite.autoscaler.rollout import DisaggregatedSetController
from llmd_lite.autoscaler.slo_autoscaler import AutoscalerConfig, SLOAwareAutoscaler
from llmd_lite.cluster import start_sim_cluster
from llmd_lite.epp.scorers import (
    HealthyPodFilter,
    MaxScorePicker,
    SchedulerPipeline,
    WeightedScorer,
    WideEPRankScorer,
)
from llmd_lite.epp.server import EndpointPicker
from llmd_lite.protocol.types import (
    BatchCreateRequest,
    BatchItem,
    BatchStatus,
    ExtProcRequestArrival,
    PodMetrics,
    PodRole,
    PodSnapshot,
    PodSpec,
    RouteAction,
    RoutingMode,
    WideEpRankState,
)


def test_slo_autoscaler_control_law_clamp_and_45s_window() -> None:
    scaler = SLOAwareAutoscaler(
        AutoscalerConfig(
            target_ttft_ms=100.0,
            target_tpot_ms=20.0,
            clamp_max=2.0,
            window_seconds=45.0,
            min_replicas=2,
            max_replicas=16,
        )
    )

    # Spike 5x over TTFT SLO -> s_raw=5.0, MUST clamp to C=2.0
    d1 = scaler.evaluate(current_replicas=2, p90_ttft_ms=500.0, p90_tpot_ms=10.0, now=0.0)
    assert d1.s_raw == pytest.approx(5.0)
    assert d1.s_clamped == pytest.approx(2.0)
    assert d1.s_ma == pytest.approx(2.0)
    assert d1.desired_replicas == 4

    # 30s later (still inside 45s window): drop to 0.6 -> MA = (2.0 + 0.6) / 2 = 1.3
    d2 = scaler.evaluate(current_replicas=4, p90_ttft_ms=60.0, p90_tpot_ms=10.0, now=30.0)
    assert d2.s_ma == pytest.approx(1.3)

    # At t=90s: previous samples (>45s old) expire -> pure recovery triggers scale-down
    d3 = scaler.evaluate(current_replicas=6, p90_ttft_ms=50.0, p90_tpot_ms=10.0, now=90.0)
    assert d3.s_ma == pytest.approx(0.5)
    assert d3.desired_replicas == 3


@pytest.mark.asyncio
async def test_lockstep_revision_rollout_blocks_cross_revision_pairing() -> None:
    ctrl = DisaggregatedSetController()
    epp = EndpointPicker(routing_mode=RoutingMode.PD_DISAGG)

    p_v1 = PodSpec(pod_id="p-v1", url="http://p1", role=PodRole.PREFILL, model_revision="v1")
    d_v1 = PodSpec(pod_id="d-v1", url="http://d1", role=PodRole.DECODE, model_revision="v1")
    d_v2 = PodSpec(pod_id="d-v2", url="http://d2", role=PodRole.DECODE, model_revision="v2")
    p_v2 = PodSpec(pod_id="p-v2", url="http://p2", role=PodRole.PREFILL, model_revision="v2")

    for sp in (p_v1, d_v1, d_v2):
        ctrl.register_pod(sp)
        epp.register_pod(sp)

    # Cannot shift traffic to v2 while v2 Prefill is missing!
    assert ctrl.set_canary_weight("v2", 0.5) is False

    # Direct request forcing v2 MUST be shed rather than pairing v1 P <-> v2 D!
    blocked = await epp.on_request_arrival(
        ExtProcRequestArrival(prompt="long context " * 80, model_revision="v2")
    )
    assert blocked.action == RouteAction.SHED
    assert "lockstep" in blocked.reason

    # Add v2 Prefill -> 50% canary split works with ZERO cross-revision violations
    ctrl.register_pod(p_v2)
    epp.register_pod(p_v2)
    assert ctrl.set_canary_weight("v2", 0.5) is True

    pods_by_id = {p.pod_id: p for p in epp.data_layer.list_snapshots()}
    for i in range(10):
        rev = ctrl.select_revision_for_request()
        req = ExtProcRequestArrival(prompt=f"q{i} " + ("token " * 100), model_revision=rev)
        dec = await epp.on_request_arrival(req)
        rec = ctrl.screener.screen_decision(dec, pods_by_id)
        assert rec.valid
        epp.flow_controller.release(req.request_id, list(pods_by_id.values()))

    assert len(ctrl.screener.violations) == 0


@pytest.mark.asyncio
async def test_gated_batch_api_pauses_under_saturation_and_completes() -> None:
    cluster = await start_sim_cluster(
        worker_configs=[{"pod_id": "w0", "gpu_profile": "h100_sxm"}],
        enable_batch=True,
        time_scale=0.005,
    )
    assert cluster.batch_processor is not None
    saturated = {"flag": True}
    cluster.batch_processor.saturation_fn = lambda: 0.95 if saturated["flag"] else 0.10

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            req = BatchCreateRequest(
                items=[BatchItem(custom_id=f"b{i}", prompt=f"Batch item {i}", max_tokens=4) for i in range(4)]
            )
            resp = await client.post(f"{cluster.proxy_url}/v1/batches", json=req.model_dump())
            assert resp.status_code == 200
            bid = resp.json()["id"]

            await asyncio.sleep(0.06)
            mid = (await client.get(f"{cluster.proxy_url}/v1/batches/{bid}")).json()
            assert mid["completed_requests"] == 0
            assert cluster.batch_processor.gate_pauses > 0

            saturated["flag"] = False
            job = await cluster.batch_processor.wait_for_batch(bid, timeout_s=10.0)
            assert job.status == BatchStatus.COMPLETED
            assert job.completed_requests == 4
    finally:
        await cluster.stop()


def test_wide_ep_rank_aware_routing() -> None:
    pod = PodSnapshot(
        spec=PodSpec(pod_id="wep-0", url="http://wep", role=PodRole.WIDE_EP, dp_size=4, ep_size=4),
        metrics=PodMetrics(
            wide_ep_ranks=[
                WideEpRankState(dp_rank=0, active_requests=6, hot_experts=[0, 1, 2, 3]),
                WideEpRankState(dp_rank=1, active_requests=1, hot_experts=[4, 5, 6, 7]),
                WideEpRankState(dp_rank=2, active_requests=0, hot_experts=[8, 9, 10, 11]),
            ]
        ),
    )
    pipe = SchedulerPipeline(
        filters=[HealthyPodFilter()],
        scorers=[WeightedScorer(WideEPRankScorer(), weight=1.0)],
        picker=MaxScorePicker(),
    )
    res = pipe.schedule([pod], ExtProcRequestArrival(prompt="MoE test", target_experts=[8, 9, 10]))
    assert res is not None
    assert res.context.selected_dp_ranks["wep-0"] == 2
