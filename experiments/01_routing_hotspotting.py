"""Experiment 01 (Milestone 1): Prefix-Cache Hot-Spotting vs. Balanced Filter->Score->Pick.

Thesis:
Routing purely by prefix-cache hit (`prefix-cache` only) causes a **hot-spotting** collapse:
every concurrent request sharing a system prompt piles onto a single pod, exploding queue
wait and P90 TTFT while peer GPUs sit completely idle.
Combining `prefix-cache` with `queue`, `kv-util`, `token-load`, and `no-hit-lru` (plus
`weighted-random` softmax picking) keeps cache affinity high when pods are cool and spills
cleanly across the cluster under burst load.
"""

from __future__ import annotations

import asyncio
from collections import Counter

import httpx
import numpy as np

from llmd_lite.cluster import start_sim_cluster
from llmd_lite.epp.kv_index import PreciseKVIndexer
from llmd_lite.epp.scorers import (
    CapacityFilter,
    HealthyPodFilter,
    KVUtilScorer,
    MaxScorePicker,
    NoHitLRUScorer,
    PrefixCacheScorer,
    QueueDepthScorer,
    SchedulerPipeline,
    TokenLoadScorer,
    WeightedRandomPicker,
    WeightedScorer,
)
from llmd_lite.epp.server import EndpointPicker


async def run_scenario(name: str, mode: str) -> dict[str, object]:
    kv = PreciseKVIndexer()
    if mode == "prefix_only":
        pipeline = SchedulerPipeline(
            filters=[HealthyPodFilter(), CapacityFilter()],
            scorers=[WeightedScorer(PrefixCacheScorer(kv), weight=10.0)],
            picker=MaxScorePicker(),
        )
    elif mode == "balanced_max":
        pipeline = SchedulerPipeline(
            filters=[HealthyPodFilter(), CapacityFilter()],
            scorers=[
                WeightedScorer(PrefixCacheScorer(kv), weight=1.5),
                WeightedScorer(QueueDepthScorer(scale=3.0), weight=3.0),
                WeightedScorer(KVUtilScorer(), weight=1.0),
                WeightedScorer(TokenLoadScorer(), weight=1.0),
                WeightedScorer(NoHitLRUScorer(), weight=0.8),
            ],
            picker=MaxScorePicker(),
        )
    else:  # balanced_weighted_random
        pipeline = SchedulerPipeline(
            filters=[HealthyPodFilter(), CapacityFilter()],
            scorers=[
                WeightedScorer(PrefixCacheScorer(kv), weight=1.5),
                WeightedScorer(QueueDepthScorer(scale=3.0), weight=3.0),
                WeightedScorer(KVUtilScorer(), weight=1.0),
                WeightedScorer(TokenLoadScorer(), weight=1.0),
            ],
            picker=WeightedRandomPicker(temperature=0.12, seed=42),
        )

    epp = EndpointPicker(kv_index=kv, pipeline=pipeline, enable_p2p_spillover=False)
    worker_cfgs = [
        {"pod_id": f"worker-{i}", "gpu_profile": "h100_sxm", "max_concurrent_reqs": 2}
        for i in range(4)
    ]
    cluster = await start_sim_cluster(
        worker_configs=worker_cfgs, epp=epp, time_scale=0.05
    )

    shared_system = ("You are an expert distributed systems engineer helping debug llm-d. " * 24)
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            # 1. Warm the shared system prompt on one pod
            await client.post(
                f"{cluster.proxy_url}/v1/completions",
                json={"prompt": shared_system + "Warmup question 0", "max_tokens": 8},
            )
            await asyncio.sleep(0.05)

            # 2. Fire a concurrent burst of 16 requests sharing the same system prefix
            async def _send(i: int) -> tuple[str, float]:
                resp = await client.post(
                    f"{cluster.proxy_url}/v1/completions",
                    json={"prompt": f"{shared_system}User query number {i}", "max_tokens": 12},
                )
                assert resp.status_code == 200
                pod = resp.headers["x-llmd-selected-pod"]
                ttft = float(resp.json()["llmd_meta"]["ttft_ms"])
                return pod, ttft

            results = await asyncio.gather(*(_send(i) for i in range(16)))
    finally:
        await cluster.stop()

    pods = Counter(p for p, _ in results)
    ttfts = [t for _, t in results]
    max_pod_share = max(pods.values()) / len(results)
    return {
        "name": name,
        "p50_ttft_ms": round(float(np.percentile(ttfts, 50)), 1),
        "p90_ttft_ms": round(float(np.percentile(ttfts, 90)), 1),
        "max_pod_share": round(max_pod_share, 2),
        "distribution": dict(sorted(pods.items())),
    }


async def main() -> None:
    print("=== Experiment 01: Prefix Hot-Spotting vs. Balanced Filter->Score->Pick ===")
    rows = [
        await run_scenario("Prefix-Cache-Only (max-score)", "prefix_only"),
        await run_scenario("Balanced Multi-Scorer (max-score)", "balanced_max"),
        await run_scenario("Balanced Multi-Scorer (weighted-random)", "balanced_weighted"),
    ]
    for r in rows:
        print(
            f"  {r['name']:42s} | P50 TTFT={r['p50_ttft_ms']:6.1f}ms | "
            f"P90 TTFT={r['p90_ttft_ms']:6.1f}ms | max_share={r['max_pod_share']:.0%} | "
            f"dist={r['distribution']}"
        )

    assert rows[0]["max_pod_share"] > rows[1]["max_pod_share"], "Expected balanced scoring to eliminate hot-spotting"
    assert rows[1]["p90_ttft_ms"] < rows[0]["p90_ttft_ms"], "Expected balanced scoring to cut P90 TTFT"
    print("PASS: Balanced multi-scorer eliminates hot-spotting and slashes P90 TTFT.")


if __name__ == "__main__":
    asyncio.run(main())
