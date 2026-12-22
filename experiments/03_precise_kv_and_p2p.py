"""Experiment 03 (Milestone 3): Approximate vs. Precise ZMQ KV Indexer, Speculative TTL & P2P Pull.

Thesis:
1. **Approximate LRU** guesses cache residency from local routing history alone: it hallucinates
   ghost hits after GPU evictions and is blind to prefixes cached via a second EPP replica.
2. **Precise ZMQ Indexer** consumes real `BlockStored` / `BlockRemoved` / `AllBlocksCleared`
   events over ZeroMQ PUB/SUB across GPU (`1.0`) and CPU (`0.8`) tiers, keeping multiple
   independent EPPs (EPP-A and EPP-B) 100% synchronized via Pod Discovery.
3. **Speculative Indexing (2.0s TTL)** prevents cold stampedes on concurrent identical prompts.
4. **CPU-to-CPU P2P Pull** lets a spillover pod pull cached blocks from a saturated peer's
   CPU/GPU cache instead of recomputing prefill from scratch!
"""

from __future__ import annotations

import asyncio

import httpx

from llmd_lite.cluster import LocalServer, find_free_port
from llmd_lite.epp.kv_index import ApproximatePrefixIndexer, PreciseKVIndexer
from llmd_lite.protocol.types import GpuProfileName, PodSpec
from llmd_lite.workers.base import create_worker_app
from llmd_lite.workers.sim_engine import SimWorkerEngine


async def main() -> None:
    print("=== Experiment 03: Approx vs. Precise ZMQ KV Indexer, Speculative TTL & P2P Pull ===")

    p0 = find_free_port()
    p1 = find_free_port()
    spec0 = PodSpec(pod_id="worker-0", url=f"http://127.0.0.1:{p0}", gpu_profile=GpuProfileName.H100_SXM)
    spec1 = PodSpec(pod_id="worker-1", url=f"http://127.0.0.1:{p1}", gpu_profile=GpuProfileName.H100_SXM)

    # Small GPU capacity (20 blocks) + larger CPU offload (128 blocks) to trigger real HBM->CPU offload
    eng0 = SimWorkerEngine(spec0, gpu_capacity_blocks=20, cpu_capacity_blocks=128, time_scale=0.01)
    eng1 = SimWorkerEngine(spec1, gpu_capacity_blocks=20, cpu_capacity_blocks=128, time_scale=0.01)
    srv0 = LocalServer(create_worker_app(eng0), port=p0)
    srv1 = LocalServer(create_worker_app(eng1), port=p1)
    await srv0.start()
    await srv1.start()

    approx_epp_a = ApproximatePrefixIndexer(estimated_capacity_chunks=256)
    precise_epp_a = PreciseKVIndexer(speculative_ttl_s=2.0)
    precise_epp_b = PreciseKVIndexer(speculative_ttl_s=2.0)  # Independent 2nd EPP replica!

    precise_epp_a.start()
    precise_epp_b.start()
    for sp in (spec0, spec1):
        precise_epp_a.discover_pod(sp)
        precise_epp_b.discover_pod(sp)
    await asyncio.sleep(0.08)

    shared_doc = ("Distributed KV cache prefix sharing eliminates redundant quadratic prefill. " * 18)
    filler_doc = ("Unrelated eviction pressure payload filling up GPU HBM blocks quickly. " * 30)

    try:
        # Part A: Speculative Indexing (before worker even completes prefill)
        precise_epp_a.record_routed("worker-0", shared_doc)
        spec_match = precise_epp_a.match_prompt("worker-0", shared_doc)
        print(
            f"  [Speculative] Before prefill completes: matched={spec_match.speculative_matched}/"
            f"{spec_match.total_blocks} blocks (score={spec_match.weighted_score:.2f})"
        )
        assert spec_match.speculative_matched == spec_match.total_blocks

        # Execute prompt on worker-0 (publishes real ZMQ BlockStored GPU events to BOTH EPP-A and EPP-B!)
        approx_epp_a.record_routed("worker-0", shared_doc)
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(
                f"{srv0.url}/v1/completions",
                json={"prompt": shared_doc, "max_tokens": 4},
            )
            await asyncio.sleep(0.08)

            # Check Multi-EPP synchronization (EPP-B NEVER saw the routing decision, only ZMQ!)
            m_b_gpu = precise_epp_b.match_prompt("worker-0", shared_doc)
            print(
                f"  [Multi-EPP]   EPP-B (via ZMQ Pod Discovery) sees worker-0 GPU hit: "
                f"{m_b_gpu.gpu_matched}/{m_b_gpu.total_blocks} (score={m_b_gpu.weighted_score:.2f})"
            )
            assert m_b_gpu.gpu_matched == m_b_gpu.total_blocks
            assert abs(m_b_gpu.weighted_score - 1.0) < 1e-6

            # Force GPU -> CPU offload on worker-0 by running a large unrelated prompt!
            await client.post(
                f"{srv0.url}/v1/completions",
                json={"prompt": filler_doc, "max_tokens": 4},
            )
            await asyncio.sleep(0.08)

            # Approximate still thinks worker-0 has 100% GPU hit (ghost hit!)
            approx_after = approx_epp_a.match_prompt("worker-0", shared_doc)
            # Precise knows blocks moved from GPU (1.0) -> CPU (0.8)!
            precise_after = precise_epp_a.match_prompt("worker-0", shared_doc)
            print(
                f"  [Evict->CPU]  Approx score={approx_after.weighted_score:.2f} (ghost GPU!) | "
                f"Precise score={precise_after.weighted_score:.2f} "
                f"(gpu={precise_after.gpu_matched}, cpu={precise_after.cpu_matched})"
            )
            assert precise_after.cpu_matched > 0
            assert precise_after.weighted_score < approx_after.weighted_score

            # Part B: CPU-to-CPU P2P Pull on Spillover to cold worker-1!
            # First measure cold recompute TTFT on worker-1 (no P2P)
            cold_resp = await client.post(
                f"{srv1.url}/v1/completions",
                json={"prompt": shared_doc, "max_tokens": 4},
            )
            cold_ttft = float(cold_resp.json()["llmd_meta"]["ttft_ms"])

            # Reset worker-1 cache, then route spillover WITH P2P pull from worker-0's CPU cache!
            await client.post(f"{srv1.url}/admin/reset")
            await asyncio.sleep(0.05)

            peer_id, peer_url, p2p_blocks = precise_epp_a.find_p2p_source(
                "worker-1", shared_doc, {"worker-0": srv0.url, "worker-1": srv1.url}
            )
            assert peer_id == "worker-0" and len(p2p_blocks) > 0

            p2p_resp = await client.post(
                f"{srv1.url}/v1/completions",
                json={
                    "prompt": shared_doc,
                    "max_tokens": 4,
                    "p2p_source_url": peer_url,
                    "p2p_block_hashes": p2p_blocks,
                },
            )
            p2p_meta = p2p_resp.json()["llmd_meta"]
            p2p_ttft = float(p2p_meta["ttft_ms"])
            print(
                f"  [P2P Pull]    Cold recompute TTFT={cold_ttft:.1f}ms vs "
                f"CPU-to-CPU P2P pull TTFT={p2p_ttft:.1f}ms "
                f"(pulled {p2p_meta['p2p_pulled_blocks']} blocks from {peer_id})"
            )
            assert p2p_ttft < cold_ttft, "P2P pull should beat cold prefill recompute!"
    finally:
        await precise_epp_a.stop()
        await precise_epp_b.stop()
        await srv0.stop()
        await srv1.stop()
        eng0.close()
        eng1.close()

    print("PASS: Multi-EPP ZMQ sync, GPU->CPU tiering, speculative TTL, and P2P pull verified.")


if __name__ == "__main__":
    asyncio.run(main())
