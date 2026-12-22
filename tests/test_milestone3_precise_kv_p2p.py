"""Milestone 3 tests: Approximate vs Precise ZMQ KVEvents, Multi-EPP, Speculative TTL & P2P Pull."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from llmd_lite.cluster import LocalServer, find_free_port
from llmd_lite.epp.kv_index import ApproximatePrefixIndexer, PreciseKVIndexer
from llmd_lite.protocol.types import GpuProfileName, PodSpec
from llmd_lite.workers.base import create_worker_app
from llmd_lite.workers.sim_engine import SimWorkerEngine


@pytest.mark.asyncio
async def test_speculative_indexing_ttl_and_confirmation() -> None:
    idx = PreciseKVIndexer(speculative_ttl_s=0.15, enable_zmq=False)
    prompt = "Speculative prefix caching prevents concurrent cold stampedes. " * 6
    idx.record_routed("pod-0", prompt)

    m1 = idx.match_prompt("pod-0", prompt)
    assert m1.speculative_matched == m1.total_blocks
    assert m1.weighted_score == pytest.approx(0.9)

    # After TTL expires without worker confirmation, speculative entry vanishes
    await asyncio.sleep(0.18)
    m2 = idx.match_prompt("pod-0", prompt)
    assert m2.matched_blocks == 0


@pytest.mark.asyncio
async def test_real_zmq_multi_epp_tiering_and_p2p_pull() -> None:
    p0 = find_free_port()
    p1 = find_free_port()
    spec0 = PodSpec(pod_id="w0", url=f"http://127.0.0.1:{p0}", gpu_profile=GpuProfileName.H100_SXM)
    spec1 = PodSpec(pod_id="w1", url=f"http://127.0.0.1:{p1}", gpu_profile=GpuProfileName.H100_SXM)

    eng0 = SimWorkerEngine(spec0, gpu_capacity_blocks=16, cpu_capacity_blocks=64, time_scale=0.005)
    eng1 = SimWorkerEngine(spec1, gpu_capacity_blocks=16, cpu_capacity_blocks=64, time_scale=0.005)
    srv0 = LocalServer(create_worker_app(eng0), port=p0)
    srv1 = LocalServer(create_worker_app(eng1), port=p1)
    await srv0.start()
    await srv1.start()

    approx = ApproximatePrefixIndexer()
    epp_a = PreciseKVIndexer()
    epp_b = PreciseKVIndexer()
    epp_a.start()
    epp_b.start()
    for sp in (spec0, spec1):
        epp_a.discover_pod(sp)
        epp_b.discover_pod(sp)
    await asyncio.sleep(0.06)

    prompt = "Precise KV cache management with chained block hashes over ZMQ. " * 12
    filler = "Eviction pressure data filling GPU blocks so old blocks move to CPU. " * 25

    try:
        approx.record_routed("w0", prompt)
        async with httpx.AsyncClient(timeout=10.0) as client:
            r0 = await client.post(f"{srv0.url}/v1/completions", json={"prompt": prompt, "max_tokens": 4})
            assert r0.status_code == 200
            await asyncio.sleep(0.06)

            # Both EPP-A and independent EPP-B receive exact GPU BlockStored via ZMQ!
            assert epp_a.match_prompt("w0", prompt).gpu_matched > 0
            assert epp_b.match_prompt("w0", prompt).weighted_score == pytest.approx(1.0)

            # Trigger GPU -> CPU LRU offload on w0
            await client.post(f"{srv0.url}/v1/completions", json={"prompt": filler, "max_tokens": 2})
            await asyncio.sleep(0.06)

            # Approximate still claims 1.0 (ghost GPU), Precise sees CPU offload (0.8 weight)
            assert approx.match_prompt("w0", prompt).weighted_score == pytest.approx(1.0)
            m_cpu = epp_a.match_prompt("w0", prompt)
            assert m_cpu.cpu_matched > 0
            assert m_cpu.weighted_score < 1.0

            # CPU-to-CPU P2P pull onto cold w1 beats cold recompute
            cold_resp = await client.post(
                f"{srv1.url}/v1/completions", json={"prompt": prompt, "max_tokens": 2}
            )
            cold_ttft = float(cold_resp.json()["llmd_meta"]["ttft_ms"])
            await client.post(f"{srv1.url}/admin/reset")
            await asyncio.sleep(0.05)

            peer_id, peer_url, blocks = epp_a.find_p2p_source(
                "w1", prompt, {"w0": srv0.url, "w1": srv1.url}
            )
            assert peer_id == "w0" and len(blocks) > 0

            p2p_resp = await client.post(
                f"{srv1.url}/v1/completions",
                json={
                    "prompt": prompt,
                    "max_tokens": 2,
                    "p2p_source_url": peer_url,
                    "p2p_block_hashes": blocks,
                },
            )
            p2p_meta = p2p_resp.json()["llmd_meta"]
            assert p2p_meta["p2p_pulled_blocks"] == len(blocks)
            assert float(p2p_meta["ttft_ms"]) < cold_ttft
    finally:
        await epp_a.stop()
        await epp_b.stop()
        await srv0.stop()
        await srv1.stop()
        eng0.close()
        eng1.close()
