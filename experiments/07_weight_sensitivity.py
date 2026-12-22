"""Experiment 07 — Scorer-weight sensitivity and queue-score normalisation (DES).

Scorer weights are configuration, not physics; the question is how sensitive the outcome is
to them, and whether min-max ("adaptive") normalisation of the queue signal matters.

Setup: the experiment 01 pool and workload at 120 req/s (near capacity), precise prefix
index, scorers = prefix-cache + queue + kv-utilisation (llm-d's default set). Grid over the
prefix weight {0, 1, 3, 6} x queue weight {0, 1, 2, 4} with kv weight 2, for three queue
scorers: llm-d's default (scraped waiting queue, min-max), this project's (running + waiting
+ in-flight credit, min-max), and the same load signal with an absolute 1/(1 + load/4)
transform. Seeds 1-3, 60 s runs.
"""

from __future__ import annotations

import random

from _common import SEEDS, aggregate, run_grid, save, write_markdown

from llmd_lite.epp.flow_control import SaturationConfig
from llmd_lite.epp.scorers import (
    CapacityFilter,
    HealthyPodFilter,
    KVUtilScorer,
    MaxScorePicker,
    PrefixCacheScorer,
    QueueDepthScorer,
    SchedulerPipeline,
    WeightedScorer,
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

DURATION, WARMUP = 60.0, 10.0
NO_FC = SaturationConfig(queue_depth_threshold=1e9, kv_cache_util_threshold=1e9, metrics_staleness_s=1e9)
PREFIX_W = (0.0, 1.0, 3.0, 6.0)
QUEUE_W = (0.0, 1.0, 2.0, 4.0)


QUEUE_VARIANTS = {
    "waiting, min-max (llm-d default)": ("adaptive", "waiting"),
    "load, min-max (llmd-lite)": ("adaptive", "load"),
    "load, absolute": ("absolute", "load"),
}


def run(norm: str, prefix_w: float, queue_w: float, seed: int) -> dict[str, float]:
    mode, signal = QUEUE_VARIANTS[norm]

    async def main() -> dict[str, float]:
        epp = make_epp(saturation=NO_FC)
        scorers = [
            WeightedScorer(PrefixCacheScorer(epp.kv_index), prefix_w),
            WeightedScorer(QueueDepthScorer(mode=mode, signal=signal), queue_w),  # type: ignore[arg-type]
            WeightedScorer(KVUtilScorer(), 2.0),
        ]
        epp.pipeline = SchedulerPipeline(
            filters=[HealthyPodFilter(), CapacityFilter()],
            scorers=[s for s in scorers if s.weight > 0],
            picker=MaxScorePicker(seed),
        )
        cluster = SimCluster(epp, seed=seed)
        for i in range(4):
            cluster.add_pod(PodConfig(pod_id=f"h100-{i}"))
        await cluster.start()
        await drive_chat(cluster, ChatWorkload(qps=120.0, duration_s=DURATION), random.Random(seed))
        await cluster.drain()
        out = summarize(cluster.results, slo_ttft_ms=500, slo_tpot_ms=50, duration_s=DURATION, warmup_s=WARMUP)
        await cluster.stop()
        return out

    return run_virtual(main())


def main() -> None:
    cells = [
        {"norm": n, "prefix_w": p, "queue_w": q, "seed": s}
        for n in QUEUE_VARIANTS
        for p in PREFIX_W
        for q in QUEUE_W
        for s in SEEDS
    ]
    rows = run_grid(run, cells)
    aggs = aggregate(rows, ["norm", "prefix_w", "queue_w"], ["goodput_rps", "ttft_p90", "prefix_hit_rate"])
    md = "## Experiment 07 — weight sensitivity at 120 req/s (goodput req/s, mean ± std over 3 seeds)\n\n"
    for norm in QUEUE_VARIANTS:
        md += f"### queue scorer: {norm}\n\n| prefix \\ queue | " + " | ".join(f"{q:g}" for q in QUEUE_W) + " |\n"
        md += "|---|" + "---|" * len(QUEUE_W) + "\n"
        for p in PREFIX_W:
            cells_md = []
            for q in QUEUE_W:
                a = next(x for x in aggs if x["norm"] == norm and x["prefix_w"] == p and x["queue_w"] == q)
                cells_md.append(f"{a['goodput_rps']:.1f} ± {a['goodput_rps_std']:.1f}")
            md += f"| {p:g} | " + " | ".join(cells_md) + " |\n"
        md += "\n"
    write_markdown("07_weight_sensitivity", md)
    save("07_weight_sensitivity", {"rows": rows, "aggregate": aggs})


if __name__ == "__main__":
    main()
