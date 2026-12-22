"""Autoscaling control law, lockstep rollouts, gated batches, DP-rank selection, DES determinism."""

from __future__ import annotations

import asyncio
import random

import httpx
import pytest

from llmd_lite.autoscaler.rollout import DisaggregatedSetController
from llmd_lite.autoscaler.slo_autoscaler import AutoscalerConfig, SLOAwareAutoscaler
from llmd_lite.cluster import start_sim_cluster
from llmd_lite.epp.scorers import (
    DPRankScorer,
    HealthyPodFilter,
    MaxScorePicker,
    SchedulerPipeline,
    WeightedScorer,
)
from llmd_lite.epp.server import EndpointPicker
from llmd_lite.protocol.types import (
    BatchCreateRequest,
    BatchItem,
    BatchStatus,
    DpRankState,
    ExtProcRequestArrival,
    PodMetrics,
    PodRole,
    PodSnapshot,
    PodSpec,
    RouteAction,
    RoutingMode,
)
from llmd_lite.sim import (
    ChatWorkload,
    PodConfig,
    SimCluster,
    drive_chat,
    make_epp,
    run_virtual,
    summarize,
)


def test_slo_autoscaler_matches_llm_d_control_law() -> None:
    cfg = AutoscalerConfig(target_ttft_ms=100, target_tpot_ms=20, min_replicas=1, max_replicas=32)
    a = SLOAwareAutoscaler(cfg)
    # 5x over SLO is clamped to C=2: d = n + ceil(n*(2/0.55 - 1)) = 4 + 11 = 15, HPA caps the
    # step at max(100%, 4 pods) -> 8.
    d1 = a.evaluate(provisioned=4, ready=4, p90_ttft_ms=500, p90_tpot_ms=5, now=0)
    assert d1.s_raw == pytest.approx(5.0) and d1.s_ma == pytest.approx(2.0)
    assert d1.formula_replicas == 15 and d1.desired_replicas == 8
    # 4 pods still warming: credit r/n = 4/8 shrinks the ask to ceil(8*(2*0.5/0.55-1)) = 7,
    # and the rate limit allows max(100% of 8, 4) = 8 per 60 s, of which 4 were already used.
    d2 = a.evaluate(provisioned=8, ready=4, p90_ttft_ms=500, p90_tpot_ms=5, now=15)
    assert d2.formula_replicas == 15 and d2.desired_replicas == 12
    # Inside the hysteresis band nothing happens.
    b = SLOAwareAutoscaler(cfg)
    assert b.evaluate(provisioned=4, ready=4, p90_ttft_ms=50, p90_tpot_ms=5, now=0).desired_replicas == 4
    # Scale-down is slow: at most 1 pod per 120 s even though the formula asks for 1 replica.
    c = SLOAwareAutoscaler(cfg)
    n, downs = 8, []
    for t in (0, 100, 130):
        n = c.evaluate(provisioned=n, ready=n, p90_ttft_ms=1, p90_tpot_ms=1, now=t).desired_replicas
        downs.append(n)
    assert downs == [7, 7, 6]


def test_slo_autoscaler_formula_values() -> None:
    a = SLOAwareAutoscaler(AutoscalerConfig())
    assert a.formula(1.1, 4, 4)[0] == 4 + 4  # ceil(4*(1.1/0.55-1)) = 4
    assert a.formula(1.1, 8, 4)[0] == 8 + 0  # credit 0.5 -> s*c = 0.55 -> no extra ask
    assert a.formula(0.2, 8, 8)[0] == 8 - 4  # floor(8*(1-0.2/0.4)) = 4
    assert a.formula(0.5, 8, 8)[0] == 8  # hysteresis band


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
        epp.register_pod(sp, local_engine=_Idle(), oracle=True)
    assert ctrl.set_canary_weight("v2", 0.5) is False
    blocked = await epp.on_request_arrival(ExtProcRequestArrival(prompt="long context " * 80, model_revision="v2"))
    assert blocked.action == RouteAction.SHED and "lockstep" in blocked.reason
    assert epp.flow_controller.in_flight_count == 0  # shed after admission releases the lease

    ctrl.register_pod(p_v2)
    epp.register_pod(p_v2, local_engine=_Idle(), oracle=True)
    assert ctrl.set_canary_weight("v2", 0.5) is True
    pods_by_id = {p.pod_id: p for p in epp.data_layer.list_snapshots()}
    for i in range(10):
        req = ExtProcRequestArrival(prompt=f"q{i} " + ("token " * 100), model_revision=ctrl.select_revision_for_request())
        dec = await epp.on_request_arrival(req)
        assert ctrl.screener.screen_decision(dec, pods_by_id).valid
        epp.flow_controller.release(req.request_id)
    assert not ctrl.screener.violations
    await epp.stop()


class _Idle:
    def get_metrics(self) -> PodMetrics:
        return PodMetrics()


@pytest.mark.asyncio
async def test_gated_batch_api_pauses_under_saturation_and_completes() -> None:
    cluster = await start_sim_cluster(worker_configs=[{"pod_id": "w0"}], enable_batch=True, time_scale=0.005)
    assert cluster.batch_processor is not None
    saturated = {"flag": True}
    cluster.batch_processor.saturation_fn = lambda: 0.95 if saturated["flag"] else 0.10
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            req = BatchCreateRequest(items=[BatchItem(custom_id=f"b{i}", prompt=f"Batch item {i}", max_tokens=4) for i in range(4)])
            bid = (await client.post(f"{cluster.proxy_url}/v1/batches", json=req.model_dump())).json()["id"]
            await asyncio.sleep(0.06)
            assert (await client.get(f"{cluster.proxy_url}/v1/batches/{bid}")).json()["completed_requests"] == 0
            assert cluster.batch_processor.gate_pauses > 0
            saturated["flag"] = False
            job = await cluster.batch_processor.wait_for_batch(bid, timeout_s=10.0)
            assert job.status == BatchStatus.COMPLETED and job.completed_requests == 4
    finally:
        await cluster.stop()


def test_dp_rank_selection_is_load_only() -> None:
    pod = PodSnapshot(
        spec=PodSpec(pod_id="wep", url="http://wep", role=PodRole.WIDE_EP, dp_size=3),
        metrics=PodMetrics(
            dp_ranks=[
                DpRankState(dp_rank=0, active_requests=6),
                DpRankState(dp_rank=1, active_requests=1, waiting_requests=2),
                DpRankState(dp_rank=2, active_requests=2),
            ]
        ),
    )
    pipe = SchedulerPipeline(filters=[HealthyPodFilter()], scorers=[WeightedScorer(DPRankScorer())], picker=MaxScorePicker())
    res = pipe.schedule([pod], ExtProcRequestArrival(prompt="MoE request"))
    assert res is not None and res.context.selected_dp_ranks["wep"] == 2


def _des_run(seed: int) -> dict[str, float]:
    async def main() -> dict[str, float]:
        c = SimCluster(make_epp(), seed=seed)
        for i in range(2):
            c.add_pod(PodConfig(pod_id=f"p{i}"))
        await c.start()
        await drive_chat(c, ChatWorkload(qps=8, duration_s=10, system_words=200, max_turns=3), random.Random(seed))
        await c.drain()
        out = summarize(c.results, slo_ttft_ms=500, slo_tpot_ms=50, duration_s=10)
        out["queue_signal"] = c.epp.scaling_signals()["p90_e2e_ttft_ms"]
        await c.stop()
        return out

    return run_virtual(main())


def test_des_is_deterministic_and_reports_epp_level_signals() -> None:
    a, b = _des_run(7), _des_run(7)
    assert a == b and a["completed"] > 20
    assert a["queue_signal"] > 0
