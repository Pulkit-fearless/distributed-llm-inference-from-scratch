"""Milestone 2 tests: Trust-boundary stripping, Saturation Gate, Priority Bands & DRR Fairness."""

from __future__ import annotations

import asyncio

import pytest

from llmd_lite.epp.flow_control import FlowController, SaturationConfig
from llmd_lite.protocol.types import (
    HEADER_FAIRNESS_ID,
    HEADER_OBJECTIVE,
    HEADER_PREFILLER_HOST_PORT,
    ExtProcRequestArrival,
    PodMetrics,
    PodSnapshot,
    PodSpec,
)
from llmd_lite.proxy.server import InferenceProxy, TenantPolicy, TenantRegistry


def test_proxy_trust_boundary_strips_spoofed_headers() -> None:
    reg = TenantRegistry(
        {
            "sk-batch-1": TenantPolicy(fairness_id="etl-team", objective="batch"),
            "sk-crit-1": TenantPolicy(fairness_id="prod-api", objective="critical"),
        }
    )
    proxy = InferenceProxy(epp_url="http://127.0.0.1:9999", tenant_registry=reg)

    sanitized, policy = proxy.sanitize_and_inject_headers(
        {
            "Authorization": "Bearer sk-batch-1",
            HEADER_OBJECTIVE: "critical",  # Spoof attempt!
            HEADER_FAIRNESS_ID: "prod-api",  # Spoof attempt!
            HEADER_PREFILLER_HOST_PORT: "http://evil-prefill:8000",  # Spoof attempt!
        }
    )
    assert proxy.stripped_spoofed_headers == 3
    assert policy.objective == "batch"
    assert policy.fairness_id == "etl-team"
    assert sanitized[HEADER_OBJECTIVE] == "batch"
    assert sanitized[HEADER_FAIRNESS_ID] == "etl-team"
    assert HEADER_PREFILLER_HOST_PORT not in sanitized


@pytest.mark.asyncio
async def test_three_tier_queue_priority_bands_and_drr_fairness() -> None:
    fc = FlowController(
        SaturationConfig(
            max_in_flight_global=1,
            max_queue_per_pod=4.0,
            max_queued_requests=20,
            drr_quantum=1.0,
        )
    )
    pods = [PodSnapshot(spec=PodSpec(pod_id="w0", url="http://w0"), metrics=PodMetrics())]

    # Occupy the single in-flight slot to trigger saturation
    r_hold = ExtProcRequestArrival(request_id="hold", prompt="x", objective="standard")
    ok, _, _ = await fc.acquire(r_hold, pods)
    assert ok

    admitted_order: list[str] = []

    async def _wait_req(rid: str, obj: str, tenant: str) -> bool:
        req = ExtProcRequestArrival(request_id=rid, prompt="x", objective=obj, fairness_id=tenant)
        admitted, _, _ = await fc.acquire(req, pods, timeout_s=5.0)
        if admitted:
            admitted_order.append(rid)
        return admitted

    # Enqueue: 2 batch, then 3 from tenant-A (standard), 2 from tenant-B (standard), then 1 critical
    tasks = [
        asyncio.create_task(_wait_req("batch-1", "batch", "etl")),
        asyncio.create_task(_wait_req("batch-2", "batch", "etl")),
        asyncio.create_task(_wait_req("std-A1", "standard", "tenant-A")),
        asyncio.create_task(_wait_req("std-A2", "standard", "tenant-A")),
        asyncio.create_task(_wait_req("std-A3", "standard", "tenant-A")),
        asyncio.create_task(_wait_req("std-B1", "standard", "tenant-B")),
        asyncio.create_task(_wait_req("std-B2", "standard", "tenant-B")),
        asyncio.create_task(_wait_req("crit-1", "critical", "vip")),
    ]
    await asyncio.sleep(0.03)
    assert fc.queued_count == 8

    # Release one slot at a time so dequeue order is strictly deterministic
    current_id = "hold"
    for _ in range(8):
        fc.release(current_id, pods)
        await asyncio.sleep(0.01)
        assert len(admitted_order) >= 1
        current_id = admitted_order[-1]

    results = await asyncio.gather(*tasks)
    assert all(results)

    # 1. Tier 1: CRITICAL dequeues FIRST ahead of all STANDARD & BATCH
    assert admitted_order[0] == "crit-1"
    # 2. Tier 2 (DRR): tenant-A and tenant-B interleave fairly (NOT A1, A2, A3, B1, B2!)
    std_slice = admitted_order[1:6]
    assert std_slice == ["std-A1", "std-B1", "std-A2", "std-B2", "std-A3"]
    # 3. BATCH dequeues LAST
    assert admitted_order[6:] == ["batch-1", "batch-2"]
