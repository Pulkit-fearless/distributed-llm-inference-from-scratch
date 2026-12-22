"""Experiment 02 (Milestone 2): Multi-Tenant Flow Control, Priority Isolation & Trust Boundary.

Thesis:
Under heavy saturation (a flood of `BATCH` jobs + noisy `STANDARD` tenant), centralized EPP
Flow Control (Saturation Gate + 3-Tier Queue: Priority Bands -> DRR Tenant Fairness -> FIFO):
1. Isolates `CRITICAL` requests from head-of-line blocking and shedding.
2. Enforces Deficit Round-Robin (DRR) fairness between competing tenants in the same band.
3. Enforces the Proxy trust boundary: untrusted clients cannot spoof
   `x-llm-d-inference-objective: critical` to jump the queue.
"""

from __future__ import annotations

import asyncio

import httpx
import numpy as np

from llmd_lite.cluster import start_sim_cluster
from llmd_lite.epp.flow_control import FlowController, SaturationConfig
from llmd_lite.epp.server import EndpointPicker
from llmd_lite.protocol.types import HEADER_FAIRNESS_ID, HEADER_OBJECTIVE
from llmd_lite.proxy.server import TenantPolicy, TenantRegistry


async def main() -> None:
    print("=== Experiment 02: Multi-Tenant Flow Control & Trust Boundary ===")
    registry = TenantRegistry(
        {
            "sk-critical": TenantPolicy(fairness_id="critical-prod", objective="critical"),
            "sk-tenant-noisy": TenantPolicy(fairness_id="tenant-noisy", objective="standard"),
            "sk-tenant-polite": TenantPolicy(fairness_id="tenant-polite", objective="standard"),
            "sk-batch": TenantPolicy(fairness_id="etl-batch", objective="batch"),
        }
    )

    # Tight global concurrency + queue limits so saturation triggers deterministically
    fc = FlowController(
        SaturationConfig(
            max_queue_per_pod=2.0,
            max_in_flight_global=2,
            max_queued_requests=10,
            batch_shed_ratio=0.40,  # BATCH sheds once >= 4 items queued
            standard_shed_ratio=0.80,
        )
    )
    epp = EndpointPicker(flow_controller=fc)
    cluster = await start_sim_cluster(
        worker_configs=[
            {"pod_id": "worker-0", "gpu_profile": "h100_sxm", "max_concurrent_reqs": 2},
            {"pod_id": "worker-1", "gpu_profile": "h100_sxm", "max_concurrent_reqs": 2},
        ],
        epp=epp,
        tenant_registry=registry,
        time_scale=0.12,
    )

    prompt = "Analyze quarterly earnings report and extract key risk metrics. " * 12

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            # 1. Verify Trust Boundary: batch client attempts to spoof critical header!
            spoof_resp = await client.post(
                f"{cluster.proxy_url}/v1/completions",
                json={"prompt": "Spoof attempt", "max_tokens": 4},
                headers={
                    "Authorization": "Bearer sk-batch",
                    HEADER_OBJECTIVE: "critical",
                    HEADER_FAIRNESS_ID: "critical-prod",
                },
            )
            assert spoof_resp.headers[HEADER_OBJECTIVE] == "batch", "Proxy failed to strip spoofed objective!"
            assert spoof_resp.headers[HEADER_FAIRNESS_ID] == "etl-batch", "Proxy failed to strip spoofed tenant!"
            print(
                f"  Trust Boundary : spoofed headers stripped={cluster.proxy.stripped_spoofed_headers} "
                f"(enforced objective={spoof_resp.headers[HEADER_OBJECTIVE]})"
            )

            # 2. Launch a massive BATCH flood + simultaneous CRITICAL + competing STANDARD tenants
            async def _call(api_key: str, tag: str) -> tuple[str, int, float]:
                resp = await client.post(
                    f"{cluster.proxy_url}/v1/completions",
                    json={"prompt": f"{prompt} [{tag}]", "max_tokens": 12},
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                q_wait = float(resp.headers.get("x-llmd-queue-wait-ms", "0.0"))
                return tag, resp.status_code, q_wait

            tasks: list[asyncio.Task[tuple[str, int, float]]] = []
            # 14 batch requests flooding the system
            for i in range(14):
                tasks.append(asyncio.create_task(_call("sk-batch", f"batch-{i}")))
            await asyncio.sleep(0.02)
            # 4 critical requests arriving mid-flood
            for i in range(4):
                tasks.append(asyncio.create_task(_call("sk-critical", f"critical-{i}")))
            # Competing standard tenants: 6 noisy vs 3 polite
            for i in range(6):
                tasks.append(asyncio.create_task(_call("sk-tenant-noisy", f"noisy-{i}")))
            for i in range(3):
                tasks.append(asyncio.create_task(_call("sk-tenant-polite", f"polite-{i}")))

            results = await asyncio.gather(*tasks)
    finally:
        await cluster.stop()

    crit = [r for r in results if r[0].startswith("critical-")]
    batch = [r for r in results if r[0].startswith("batch-")]
    polite = [r for r in results if r[0].startswith("polite-")]
    noisy = [r for r in results if r[0].startswith("noisy-")]

    crit_ok = sum(1 for _, code, _ in crit if code == 200)
    batch_shed = sum(1 for _, code, _ in batch if code == 429)
    crit_wait = float(np.mean([w for _, c, w in crit if c == 200]))
    batch_wait = float(np.mean([w for _, c, w in batch if c == 200])) if any(c == 200 for _, c, _ in batch) else 0.0
    polite_ok = sum(1 for _, code, _ in polite if code == 200)
    noisy_ok = sum(1 for _, code, _ in noisy if code == 200)

    print(f"  CRITICAL       : {crit_ok}/{len(crit)} succeeded (0 shed), avg queue wait={crit_wait:.1f}ms")
    print(f"  BATCH flood    : {len(batch) - batch_shed}/{len(batch)} succeeded, {batch_shed} shed (429), avg wait={batch_wait:.1f}ms")
    print(f"  STANDARD DRR   : polite={polite_ok}/{len(polite)} ok, noisy={noisy_ok}/{len(noisy)} ok")

    assert crit_ok == len(crit), "CRITICAL traffic must never be shed under batch flood!"
    assert batch_shed > 0, "Expected BATCH flood to hit saturation shedding ceiling!"
    assert polite_ok >= 2, "DRR fairness should protect polite tenant from starvation!"
    print("PASS: Priority isolation, DRR fairness, and trust-boundary stripping verified.")


if __name__ == "__main__":
    asyncio.run(main())
