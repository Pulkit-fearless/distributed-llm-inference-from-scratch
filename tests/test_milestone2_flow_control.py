"""Trust boundary, saturation semantics, priority/fairness/ordering, and lease/timeout safety."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from llmd_lite import clock
from llmd_lite.cluster import start_sim_cluster
from llmd_lite.epp.flow_control import FlowController, SaturationConfig, SaturationDetector
from llmd_lite.protocol.types import (
    HEADER_FAIRNESS_ID,
    HEADER_MODEL_REVISION,
    HEADER_OBJECTIVE,
    HEADER_PREFILLER_HOST_PORT,
    HEADER_SESSION_ID,
    ExtProcRequestArrival,
    PodMetrics,
    PodSnapshot,
    PodSpec,
)
from llmd_lite.proxy.server import InferenceProxy, TenantPolicy, TenantRegistry
from llmd_lite.sim.virtual_loop import run_virtual


def _pod(pid: str = "w0", *, waiting: int = 0, kv: float = 0.0, age_s: float = 0.0, in_flight: int = 0) -> PodSnapshot:
    return PodSnapshot(
        spec=PodSpec(pod_id=pid, url=f"http://{pid}"),
        metrics=PodMetrics(num_requests_waiting=waiting, gpu_cache_usage_perc=kv, scraped_at=clock.now() - age_s),
        in_flight=in_flight,
    )


def _req(rid: str, obj: str = "standard", tenant: str = "t", slo: float | None = None) -> ExtProcRequestArrival:
    return ExtProcRequestArrival(request_id=rid, prompt="x", objective=obj, fairness_id=tenant, target_slo_ttft_ms=slo)


def test_proxy_trust_boundary_strips_router_owned_headers() -> None:
    reg = TenantRegistry({"sk-batch-1": TenantPolicy(fairness_id="etl-team", objective="batch")})
    proxy = InferenceProxy(epp_url="http://127.0.0.1:9999", tenant_registry=reg)
    sanitized, policy = proxy.sanitize_and_inject_headers(
        {
            "Authorization": "Bearer sk-batch-1",
            HEADER_OBJECTIVE: "critical",
            HEADER_FAIRNESS_ID: "prod-api",
            HEADER_PREFILLER_HOST_PORT: "http://evil-prefill:8000",
            HEADER_MODEL_REVISION: "v2-canary",  # clients must not pick a rollout revision
            "x-gateway-inference-objective": "critical",  # deprecated alias
            HEADER_SESSION_ID: "abc",
        }
    )
    assert proxy.stripped_spoofed_headers == 5
    assert (policy.objective, policy.fairness_id) == ("batch", "etl-team")
    assert sanitized[HEADER_OBJECTIVE] == "batch"
    assert HEADER_PREFILLER_HOST_PORT not in sanitized and HEADER_MODEL_REVISION not in sanitized
    assert sanitized[HEADER_SESSION_ID] == "etl-team:abc"  # namespaced by tenant


def test_saturation_detector_semantics() -> None:
    util = SaturationDetector(SaturationConfig())  # llm-d Router utilization-detector defaults
    # One hot pod (waiting 10 -> score 2.0) and one idle pod average to 1.0 -> saturated.
    assert util.saturation_ratio([_pod("a", waiting=10), _pod("b")]) == pytest.approx(1.0)
    # Stale metrics count as fully saturated under the default staleness policy...
    assert util.saturation_ratio([_pod("a", age_s=1.0), _pod("b")]) == pytest.approx(0.5)
    assert util.is_saturated([_pod("a", age_s=1.0)])
    # ...or are excluded under "ignore".
    ignore = SaturationDetector(SaturationConfig(stale_policy="ignore"))
    assert ignore.saturation_ratio([_pod("a", age_s=1.0), _pod("b", waiting=1)]) == pytest.approx(0.2)
    # Scrape-lag credit: 6 dispatched requests the scrape hasn't seen yet count as waiting.
    assert util.saturation_ratio([_pod("a", in_flight=6)]) == pytest.approx(6 / 5)
    # GIE v0.5 "headroom" policy: saturated iff NO fresh pod has headroom.
    head = SaturationDetector(SaturationConfig(policy="headroom"))
    assert not head.is_saturated([_pod("a", waiting=50), _pod("b")])
    assert head.is_saturated([_pod("a", waiting=50), _pod("b", kv=0.95)])
    assert head.is_saturated([_pod("a", waiting=50), _pod("b", age_s=1.0)])
    assert head.is_saturated([])


def test_three_tier_priority_then_token_cost_drr() -> None:
    async def main() -> list[str]:
        fc = FlowController(SaturationConfig(max_in_flight_global=1, drr_quantum_tokens=512))
        fc.pods_provider = lambda: [_pod()]
        assert (await fc.acquire(_req("hold"))).admitted
        order: list[str] = []

        async def wait(rid: str, obj: str, tenant: str) -> None:
            if (await fc.acquire(_req(rid, obj, tenant), cost=300)).admitted:
                order.append(rid)

        specs = [("b1", "batch", "etl"), ("b2", "batch", "etl")]
        specs += [(f"A{i}", "standard", "A") for i in (1, 2, 3)] + [(f"B{i}", "standard", "B") for i in (1, 2)]
        specs += [("crit", "critical", "vip")]
        tasks = [asyncio.create_task(wait(*s)) for s in specs]
        await asyncio.sleep(0.01)
        assert fc.queued_count == 8
        current = "hold"
        for _ in range(8):
            fc.release(current)
            await asyncio.sleep(0.001)
            current = order[-1]
        await asyncio.gather(*tasks)
        return order

    order = run_virtual(main())
    assert order[0] == "crit"
    # DRR, quantum 512 tokens, cost 300: A serves 1 (deficit 212), B serves 1, A's carried
    # deficit + quantum (724) covers 2 more, then B. Fair in tokens, not request count.
    assert order[1:6] == ["A1", "B1", "A2", "A3", "B2"]
    assert order[6:] == ["b1", "b2"]


def test_drr_is_fair_in_tokens_not_requests() -> None:
    async def main() -> dict[str, float]:
        fc = FlowController(SaturationConfig(max_in_flight_global=1, drr_quantum_tokens=512, max_queued_requests=1000))
        fc.pods_provider = lambda: [_pod()]
        assert (await fc.acquire(_req("hold", tenant="x"))).admitted
        served: dict[str, float] = {"heavy": 0.0, "light": 0.0}
        cost = {"heavy": 2000.0, "light": 100.0}
        rids: list[str] = []

        async def one(rid: str, tenant: str) -> None:
            if (await fc.acquire(_req(rid, tenant=tenant), cost=cost[tenant])).admitted:
                rids.append(rid)
                served[tenant] += cost[tenant]

        tasks = [asyncio.create_task(one(f"{t}{i}", t)) for i in range(60) for t in ("heavy", "light")]
        await asyncio.sleep(0.01)
        cur = "hold"
        for _ in range(40):  # serve while both flows stay backlogged
            fc.release(cur)
            await asyncio.sleep(0.001)
            cur = rids[-1]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return served

    served = run_virtual(main())
    ratio = served["heavy"] / served["light"]
    assert 0.6 < ratio < 1.7, served  # plain request round-robin would give 20x


def test_edf_orders_a_flow_by_request_deadline() -> None:
    async def main(ordering: str) -> list[str]:
        fc = FlowController(SaturationConfig(max_in_flight_global=1, ordering=ordering))  # type: ignore[arg-type]
        fc.pods_provider = lambda: [_pod()]
        assert (await fc.acquire(_req("hold"))).admitted
        order: list[str] = []

        async def one(rid: str, slo: float) -> None:
            if (await fc.acquire(_req(rid, slo=slo))).admitted:
                order.append(rid)

        tasks = [asyncio.create_task(one("relaxed", 5000)), asyncio.create_task(one("urgent", 100))]
        await asyncio.sleep(0.01)
        fc.release("hold")
        await asyncio.sleep(0.001)
        fc.release(order[-1])
        await asyncio.gather(*tasks)
        return order

    assert run_virtual(main("fcfs")) == ["relaxed", "urgent"]
    assert run_virtual(main("edf")) == ["urgent", "relaxed"]


def test_lost_completion_does_not_leak_slots() -> None:
    """If `/epp/response` never arrives, the lease expires and capacity comes back."""

    async def main() -> tuple[int, int, bool]:
        fc = FlowController(SaturationConfig(max_in_flight_global=2, lease_ttl_s=5.0, dispatch_interval_s=0.05))
        fc.pods_provider = lambda: [_pod()]
        fc.start()
        assert (await fc.acquire(_req("lost-1"))).admitted
        assert (await fc.acquire(_req("lost-2"))).admitted  # completions for both are "lost"
        queued = asyncio.create_task(fc.acquire(_req("next"), timeout_s=60))
        await asyncio.sleep(1.0)
        before = fc.in_flight_count
        admitted = (await queued).admitted
        await fc.stop()
        return before, fc.leases_reaped, admitted

    before, reaped, admitted = run_virtual(main())
    assert before == 2 and reaped == 2 and admitted


def test_timeout_racing_admission_never_reports_shed_with_a_lease() -> None:
    """Admission and queue expiry firing at the same virtual instant must agree:
    the caller is told "admitted" iff a lease exists (no leak, no phantom admission)."""

    async def main(release_first: bool, at: float, dispatcher: bool) -> tuple[bool, bool]:
        fc = FlowController(SaturationConfig(max_in_flight_global=1, dispatch_interval_s=0.05))
        fc.pods_provider = lambda: [_pod()]
        if dispatcher:
            fc.start()
        assert (await fc.acquire(_req("hold"))).admitted
        loop = asyncio.get_running_loop()
        t = loop.time()
        if release_first:
            loop.call_at(t + at, fc.release, "hold")
        res_task = asyncio.create_task(fc.acquire(_req("racer"), timeout_s=1.0))
        await asyncio.sleep(0)
        if not release_first:
            loop.call_at(t + at, fc.release, "hold")
        res = await res_task
        await fc.stop()
        return res.admitted, fc.get_lease("racer") is not None

    # 1.0 = item TTL (dispatcher expiry), 1.05 = acquire()'s backstop wait_for timeout.
    for at in (1.0, 1.05):
        for dispatcher in (False, True):
            for release_first in (True, False):
                admitted, has_lease = run_virtual(main(release_first, at, dispatcher))
                assert admitted == has_lease, (at, dispatcher, release_first)


def test_dispatcher_admits_when_metric_saturation_clears_without_any_release() -> None:
    async def main() -> float:
        state = {"waiting": 20}
        fc = FlowController(SaturationConfig(dispatch_interval_s=0.01))
        fc.pods_provider = lambda: [_pod(waiting=state["waiting"])]
        fc.start()
        start = clock.now()
        task = asyncio.create_task(fc.acquire(_req("r"), timeout_s=10))
        await asyncio.sleep(0.5)
        assert not task.done()  # pool saturated by metrics alone, nothing of ours in flight
        state["waiting"] = 0
        res = await task
        await fc.stop()
        assert res.admitted
        return clock.now() - start

    assert run_virtual(main()) < 0.6


@pytest.mark.asyncio
async def test_proxy_release_failure_is_recovered_by_lease_ttl() -> None:
    cluster = await start_sim_cluster(worker_configs=[{"pod_id": "w0"}], time_scale=0.005)
    fc = cluster.epp.flow_controller
    fc.config.lease_ttl_s = 0.3

    async def lost(_completion: object) -> bool:
        return False  # simulate every completion RPC being lost

    cluster.proxy._send_completion = lost  # type: ignore[method-assign]
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            for _ in range(3):
                r = await client.post(f"{cluster.proxy_url}/v1/completions", json={"prompt": "hi " * 20, "max_tokens": 2})
                assert r.status_code == 200
        assert fc.in_flight_count == 3
        await asyncio.sleep(0.5)
        assert fc.in_flight_count == 0 and fc.leases_reaped == 3
    finally:
        await cluster.stop()


@pytest.mark.asyncio
async def test_backend_failure_releases_the_slot() -> None:
    cluster = await start_sim_cluster(worker_configs=[{"pod_id": "w0"}], time_scale=0.005)
    try:
        _, srv = cluster.workers["w0"]
        await srv.stop()  # pod dies after the EPP last scraped it
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(f"{cluster.proxy_url}/v1/completions", json={"prompt": "hi", "max_tokens": 2})
        assert r.status_code == 502
        assert cluster.epp.flow_controller.in_flight_count == 0
    finally:
        await cluster.stop()
