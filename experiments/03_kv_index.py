"""Experiment 03 — Approximate vs precise KV index, event loss + resync, and P2P pulls (DES).

Part A — index accuracy under KV pressure. llm-d default weights with (i) the approximate
  prefix index (built only from this EPP's routing history, character chunks) and (ii) the
  precise index (worker KV events). Each pod has only 40k tokens of KV (2,500 blocks) so the
  shared-prefix chat workload causes evictions. "ghost hit" = mean over requests of
  max(0, index-predicted hit ratio - hit ratio the pod actually had).
Part B — event loss. Precise index while 5 % of KV events are dropped in transit, with and
  without the (epoch, seq) gap detection + snapshot resync.
Part C — P2P KV pulls (llm-d's experimental feature; simulated transfer). Cache-oblivious
  least-request routing, write-through CPU offload, with and without naming a CPU-tier peer
  source (min delta 64 tokens, 45 GB/s RDMA). Shows how much of the cache benefit a pull can
  recover when routing does not follow the cache.
Common: 4 x H100, Llama-3.1-8B, 50 ms scrape, 60 s runs, first 10 s excluded, seeds 1-3.
"""

from __future__ import annotations

import random

import numpy as np
from _common import SEEDS, aggregate, run_grid, save, table, write_markdown

from llmd_lite.epp.flow_control import SaturationConfig
from llmd_lite.epp.kv_index import ApproximatePrefixIndexer, PreciseKVIndexer
from llmd_lite.epp.profiles import make_pipeline
from llmd_lite.sim import (
    ChatWorkload,
    PodConfig,
    SimCluster,
    drive_chat,
    make_epp,
    run_virtual,
    summarize,
)

DURATION, WARMUP = 60.0, 10.0
NO_FC = SaturationConfig(queue_depth_threshold=1e9, kv_cache_util_threshold=1e9, metrics_staleness_s=1e9)


def run(
    part: str,
    variant: str,
    seed: int,
    qps: float = 80.0,
    index: str = "precise",
    profile: str = "llm-d-default",
    drop: float = 0.0,
    resync: bool = True,
    p2p: bool = False,
    capacity: int = 2500,
    write_through: bool = False,
) -> dict[str, float]:
    async def main() -> dict[str, float]:
        kv = (
            ApproximatePrefixIndexer(estimated_capacity_chunks=2500)
            if index == "approx"
            else PreciseKVIndexer(enable_zmq=False)
        )
        epp = make_epp(kv_index=kv, saturation=NO_FC, enable_p2p_spillover=p2p)
        epp.pipeline = make_pipeline(profile, epp, seed=seed)
        cluster = SimCluster(epp, kv_event_drop_prob=drop, seed=seed)
        if not resync and isinstance(kv, PreciseKVIndexer):
            kv.snapshot_fetcher = None
        for i in range(4):
            cluster.add_pod(PodConfig(pod_id=f"h100-{i}", capacity_blocks=capacity, cpu_write_through=write_through))
        await cluster.start()
        await drive_chat(cluster, ChatWorkload(qps=qps, duration_s=DURATION, n_system_prompts=16), random.Random(seed))
        await cluster.drain()
        out = summarize(cluster.results, slo_ttft_ms=500, slo_tpot_ms=50, duration_s=DURATION, warmup_s=WARMUP)
        ok = [r for r in cluster.results if r.arrival >= WARMUP and r.prompt_tokens > 0]
        ghost = [max(0.0, r.extra.get("predicted_hit", 0.0) - r.hit_tokens / r.prompt_tokens) for r in ok]
        out["ghost_hit"] = float(np.mean(ghost)) if ghost else 0.0
        out["p2p_frac"] = float(np.mean([bool(r.extra.get("p2p_pulled_blocks")) for r in ok])) if ok else 0.0
        if isinstance(kv, PreciseKVIndexer):
            out["gaps"] = float(kv.gaps_detected)
            out["resyncs"] = float(kv.resyncs_completed)
        await cluster.stop()
        return out

    return run_virtual(main())


def main() -> None:
    cells = []
    for s in SEEDS:
        cells += [
            {"part": "A", "variant": "approximate index", "index": "approx", "seed": s},
            {"part": "A", "variant": "precise index", "index": "precise", "seed": s},
            {"part": "B", "variant": "5% events dropped, no resync", "drop": 0.05, "resync": False, "seed": s},
            {"part": "B", "variant": "5% events dropped, gap resync", "drop": 0.05, "resync": True, "seed": s},
            {"part": "C", "variant": "least-request", "profile": "least-request", "write_through": True, "seed": s},
            {"part": "C", "variant": "least-request + P2P pull", "profile": "least-request", "write_through": True, "p2p": True, "seed": s},
            {"part": "C", "variant": "llm-d default (precise), no P2P", "profile": "llm-d-default", "write_through": True, "seed": s},
        ]
    rows = run_grid(run, cells)
    metrics = ["goodput_rps", "ttft_p50", "ttft_p90", "prefix_hit_rate", "ghost_hit", "p2p_frac", "slo_attainment"]
    aggs = aggregate(rows, ["part", "variant"], metrics)
    cols = [
        ("prefix_hit_rate", "actual prefix hit", 2),
        ("ghost_hit", "ghost hit", 3),
        ("ttft_p50", "TTFT p50 (ms)", 0),
        ("ttft_p90", "TTFT p90 (ms)", 0),
        ("goodput_rps", "goodput (req/s)", 1),
        ("p2p_frac", "reqs w/ P2P pull", 2),
    ]
    md = "## Experiment 03 — KV index accuracy, event loss, P2P (4×H100, 80 req/s, 40k-token KV/pod)\n\n"
    for part, title in (("A", "Part A — approximate vs precise"), ("B", "Part B — 5% KV-event loss"), ("C", "Part C — P2P pulls (extension of the routing study)")):
        md += f"### {title}\n\n" + table([a for a in aggs if a["part"] == part], cols, ["variant"]) + "\n\n"
    write_markdown("03_kv_index", md)
    save("03_kv_index", {"rows": rows, "aggregate": aggs})


if __name__ == "__main__":
    main()
