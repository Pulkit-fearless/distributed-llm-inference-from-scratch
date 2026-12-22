"""Experiment 06: SLO Autoscaling, Lockstep Rollouts, Gated Batch & Wide-EP Routing.

Demonstrates four operational & scaling mechanisms:
1. **SLO-Aware KEDA Autoscaler**: `s_raw = max(P90_TTFT/S_ttft, P90_TPOT/S_tpot)`, clamped at
   `C = 2.0`, smoothed over a 45-second moving average window.
2. **`DisaggregatedSet` Lockstep Revision Rollout**: guarantees ZERO cross-revision `v1 P <-> v2 D`
   pairings during a canary rollout and blocks incomplete `v2` pairs.
3. **OpenAI `/v1/batches` + Gated Async Processor**: pauses batch dispatch under interactive
   saturation (`gate_pauses > 0`) and drains cleanly when headroom opens.
4. **Wide-EP (DP Attention + EP MoE Experts) Rank-Aware Routing**: steers requests to DP ranks
   with matching hot experts and lower active load, cutting All-to-All latency.
"""

from __future__ import annotations

import asyncio

import httpx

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
    ExtProcRequestArrival,
    GpuProfileName,
    PodMetrics,
    PodRole,
    PodSnapshot,
    PodSpec,
    RoutingMode,
    WideEpRankState,
)


def demo_slo_autoscaler() -> None:
    print("  [6A] SLO-Aware KEDA Autoscaler (S_ttft=150ms, S_tpot=25ms, C=2.0, 45s MA):")
    scaler = SLOAwareAutoscaler(
        AutoscalerConfig(
            target_ttft_ms=150.0,
            target_tpot_ms=25.0,
            clamp_max=2.0,
            window_seconds=45.0,
            min_replicas=2,
            max_replicas=16,
        )
    )
    # Simulated 15s-step trace: steady -> 3x TTFT spike (clamped to 2.0!) -> recovery
    trace = [
        (0.0, 120.0, 18.0),
        (15.0, 480.0, 22.0),  # s_raw = 3.2 -> clamped to 2.0
        (30.0, 450.0, 24.0),  # s_raw = 3.0 -> clamped to 2.0
        (45.0, 420.0, 25.0),
        (75.0, 90.0, 14.0),   # recovered well below SLO
        (105.0, 80.0, 12.0),
    ]
    replicas = 2
    for t, ttft, tpot in trace:
        dec = scaler.evaluate(current_replicas=replicas, p90_ttft_ms=ttft, p90_tpot_ms=tpot, now=t)
        print(
            f"       t={t:5.0f}s | P90 TTFT={ttft:5.0f}ms TPOT={tpot:4.0f}ms | "
            f"s_raw={dec.s_raw:4.2f} -> clamp={dec.s_clamped:4.2f} -> ma45={dec.s_ma:4.2f} | "
            f"replicas: {replicas} -> {dec.desired_replicas}"
        )
        assert dec.s_clamped <= 2.0
        replicas = dec.desired_replicas
    assert any(d.desired_replicas > 2 for d in scaler.history)


async def demo_lockstep_rollout() -> None:
    print("  [6B] DisaggregatedSet Lockstep Revision Rollout Screener:")
    ctrl = DisaggregatedSetController()
    epp = EndpointPicker(routing_mode=RoutingMode.PD_DISAGG)

    p_v1 = PodSpec(pod_id="p-v1-0", url="http://p-v1", role=PodRole.PREFILL, model_revision="v1")
    d_v1 = PodSpec(pod_id="d-v1-0", url="http://d-v1", role=PodRole.DECODE, model_revision="v1")
    d_v2 = PodSpec(pod_id="d-v2-0", url="http://d-v2", role=PodRole.DECODE, model_revision="v2")
    p_v2 = PodSpec(pod_id="p-v2-0", url="http://p-v2", role=PodRole.PREFILL, model_revision="v2")

    for sp in (p_v1, d_v1):
        ctrl.register_pod(sp)
        epp.register_pod(sp)

    # Register ONLY v2 Decode (missing v2 Prefill!) -> canary shift MUST be rejected!
    ctrl.register_pod(d_v2)
    epp.register_pod(d_v2)
    assert ctrl.set_canary_weight("v2", 0.5) is False, "Incomplete v2 pair must be blocked!"

    # Also verify EPP directly sheds/blocks if someone forces revision=v2 before p_v2 exists
    bad_req = ExtProcRequestArrival(prompt="Long prompt " * 80, model_revision="v2")
    bad_dec = await epp.on_request_arrival(bad_req)
    assert bad_dec.action.value == "shed" and "lockstep" in bad_dec.reason

    # Now bring up matching v2 Prefill -> atomic RevisionPair ready -> 50% canary rollout!
    ctrl.register_pod(p_v2)
    epp.register_pod(p_v2)
    assert ctrl.set_canary_weight("v2", 0.5) is True

    pods_by_id = {p.pod_id: p for p in epp.data_layer.list_snapshots()}
    for i in range(20):
        rev = ctrl.select_revision_for_request()
        req = ExtProcRequestArrival(prompt=f"Rollout query {i}: " + ("context " * 80), model_revision=rev)
        dec = await epp.on_request_arrival(req)
        audit = ctrl.screener.screen_decision(dec, pods_by_id)
        assert audit.valid, audit.reason
        epp.flow_controller.release(req.request_id, list(pods_by_id.values()))

    v1_cnt = sum(1 for r in ctrl.screener.records if r.decode_revision == "v1")
    v2_cnt = sum(1 for r in ctrl.screener.records if r.decode_revision == "v2")
    print(
        f"       Screened {len(ctrl.screener.records)} routes: v1={v1_cnt}, v2={v2_cnt}, "
        f"cross-revision violations={len(ctrl.screener.violations)}"
    )
    assert len(ctrl.screener.violations) == 0 and v1_cnt > 0 and v2_cnt > 0


async def demo_gated_batch() -> None:
    print("  [6C] OpenAI `/v1/batches` + Gated Async Batch Processor:")
    cluster = await start_sim_cluster(
        worker_configs=[{"pod_id": "worker-0", "gpu_profile": "h100_sxm", "max_concurrent_reqs": 4}],
        enable_batch=True,
        time_scale=0.02,
    )
    assert cluster.batch_processor is not None

    # Simulate an interactive traffic spike by temporarily raising saturation_fn above 0.70
    spike_active = {"on": True}
    cluster.batch_processor.saturation_fn = lambda: 0.92 if spike_active["on"] else 0.15

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            batch_req = BatchCreateRequest(
                items=[
                    BatchItem(custom_id=f"item-{i}", prompt=f"Batch summarize doc {i}", max_tokens=6)
                    for i in range(6)
                ],
                fairness_id="nightly-eval",
            )
            resp = await client.post(
                f"{cluster.proxy_url}/v1/batches", json=batch_req.model_dump()
            )
            assert resp.status_code == 200
            batch_id = resp.json()["id"]

            # Hold spike briefly -> batch processor MUST gate/pause without dispatching
            await asyncio.sleep(0.08)
            mid_status = (await client.get(f"{cluster.proxy_url}/v1/batches/{batch_id}")).json()
            assert mid_status["completed_requests"] == 0
            assert cluster.batch_processor.gate_pauses > 0

            # Release spike -> batch drains to 100% completion
            spike_active["on"] = False
            final_job = await cluster.batch_processor.wait_for_batch(batch_id, timeout_s=10.0)
            print(
                f"       Batch {final_job.id}: status={final_job.status.value}, "
                f"completed={final_job.completed_requests}/{final_job.total_requests}, "
                f"gate_pauses_during_spike={cluster.batch_processor.gate_pauses}"
            )
            assert final_job.completed_requests == 6
    finally:
        await cluster.stop()


def demo_wide_ep() -> None:
    print("  [6D] Wide-EP (DP Attention + EP MoE Experts) Rank-Aware Routing:")
    pod = PodSnapshot(
        spec=PodSpec(
            pod_id="wide-ep-0",
            url="http://wide-ep-0",
            role=PodRole.WIDE_EP,
            gpu_profile=GpuProfileName.H100_SXM,
            dp_size=4,
            ep_size=4,
        ),
        metrics=PodMetrics(
            wide_ep_ranks=[
                WideEpRankState(dp_rank=0, active_requests=5, hot_experts=[0, 1, 2, 3]),
                WideEpRankState(dp_rank=1, active_requests=1, hot_experts=[4, 5, 6, 7]),
                WideEpRankState(dp_rank=2, active_requests=4, hot_experts=[8, 9, 10, 11]),
                WideEpRankState(dp_rank=3, active_requests=0, hot_experts=[12, 13, 14, 15]),
            ]
        ),
    )
    pipe = SchedulerPipeline(
        filters=[HealthyPodFilter()],
        scorers=[WeightedScorer(WideEPRankScorer(), weight=1.0)],
        picker=MaxScorePicker(),
    )
    req = ExtProcRequestArrival(prompt="MoE reasoning query", target_experts=[4, 5, 6])
    res = pipe.schedule([pod], req)
    assert res is not None
    chosen_rank = res.context.selected_dp_ranks["wide-ep-0"]
    print(
        f"       Target MoE experts=[4,5,6] -> selected DP rank={chosen_rank} "
        f"(hot_experts=[4,5,6,7], active=1)"
    )
    assert chosen_rank == 1


async def main() -> None:
    print("=== Experiment 06: Autoscaling, Lockstep Rollouts, Gated Batch & Wide-EP ===")
    demo_slo_autoscaler()
    await demo_lockstep_rollout()
    await demo_gated_batch()
    demo_wide_ep()
    print("PASS: All 4 scaling, rollout, batch, and Wide-EP mechanisms verified.")


if __name__ == "__main__":
    asyncio.run(main())
