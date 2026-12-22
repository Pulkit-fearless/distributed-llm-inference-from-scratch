"""Experiment 01 — Routing policies on a shared-prefix multi-turn workload (DES, virtual clock).

Question: how much do cache- and load-aware routing buy over what a plain Kubernetes Service
or Envoy would do, and how robust is load-aware routing to stale metrics?

Setup (all simulated; see README "Methodology"):
  * 4 x H100-SXM, Llama-3.1-8B (roofline step model, chunked prefill budget 2048, 64 seqs).
  * Workload: 8 system prompts of ~1.2k tokens with Zipf(1.1) popularity, sessions of 2-6
    turns (each turn re-sends the conversation incl. the model's previous answers), user
    turns ~120 tokens (lognormal), outputs ~120 tokens (lognormal, max 512), think time
    exp(3 s). Poisson session arrivals sized to the target request rate.
  * EPP scrapes metrics every 50 ms (llm-d default); KV events arrive after 2 ms.
    Flow control disabled here (upstream default) to isolate routing.
  * SLO: TTFT <= 500 ms and TPOT <= 50 ms. Goodput = requests/s meeting both.
  * 60 s per run, first 10 s excluded, seeds 1-3, mean ± sample std.
Part B repeats the most loaded point with stale metrics (1 s scrape interval + 0.5 s lag).
"""

from __future__ import annotations

import random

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
SLO_TTFT, SLO_TPOT = 500.0, 50.0
NO_FLOW_CONTROL = SaturationConfig(queue_depth_threshold=1e9, kv_cache_util_threshold=1e9, metrics_staleness_s=1e9)

POLICIES = {
    "random": ("random", "precise"),
    "round-robin": ("round-robin", "precise"),
    "least-request": ("least-request", "precise"),
    "prefix-only": ("prefix-only", "precise"),
    "llm-d default (approx prefix)": ("llm-d-default", "approx"),
    "llm-d default (precise prefix)": ("llm-d-default", "precise"),
    "llmd-lite": ("llmd-lite", "precise"),
}


def run(policy: str, qps: float, seed: int, scrape_s: float = 0.05, lag_s: float = 0.0) -> dict[str, float]:
    profile, index = POLICIES[policy]

    async def main() -> dict[str, float]:
        kv = ApproximatePrefixIndexer(estimated_capacity_chunks=4096) if index == "approx" else PreciseKVIndexer(enable_zmq=False)
        epp = make_epp(kv_index=kv, saturation=NO_FLOW_CONTROL)
        epp.pipeline = make_pipeline(profile, epp, seed=seed)
        cluster = SimCluster(epp, scrape_interval_s=scrape_s, metrics_lag_s=lag_s, seed=seed)
        for i in range(4):
            cluster.add_pod(PodConfig(pod_id=f"h100-{i}"))
        await cluster.start()
        await drive_chat(cluster, ChatWorkload(qps=qps, duration_s=DURATION), random.Random(seed))
        await cluster.drain()
        out = summarize(cluster.results, slo_ttft_ms=SLO_TTFT, slo_tpot_ms=SLO_TPOT, duration_s=DURATION, warmup_s=WARMUP)
        per_pod = [sum(1 for r in cluster.results if r.pod_id == p) for p in cluster.engines]
        out["max_pod_share"] = max(per_pod) / max(1, sum(per_pod))
        await cluster.stop()
        return out

    return run_virtual(main())


METRICS = ["goodput_rps", "slo_attainment", "ttft_p50", "ttft_p90", "tpot_p90", "prefix_hit_rate", "max_pod_share"]
COLS = [
    ("goodput_rps", "goodput (req/s)", 1),
    ("slo_attainment", "SLO attainment", 2),
    ("ttft_p50", "TTFT p50 (ms)", 0),
    ("ttft_p90", "TTFT p90 (ms)", 0),
    ("tpot_p90", "TPOT p90 (ms)", 1),
    ("prefix_hit_rate", "prefix hit", 2),
    ("max_pod_share", "max pod share", 2),
]


def main() -> None:
    qps_levels = [60.0, 100.0, 140.0]
    rows = run_grid(run, [{"policy": p, "qps": q, "seed": s} for q in qps_levels for p in POLICIES for s in SEEDS])
    part_a = aggregate(rows, ["qps", "policy"], METRICS)
    stale_policies = ["least-request", "llm-d default (precise prefix)", "llmd-lite"]
    stale_rows = run_grid(
        run,
        [
            {"policy": p, "qps": 100.0, "seed": s, "scrape_s": sc, "lag_s": lag}
            for p in stale_policies
            for s in SEEDS
            for sc, lag in ((0.05, 0.0), (1.0, 0.5))
        ],
    )
    for r in stale_rows:
        r["metrics"] = "fresh (50 ms)" if r["scrape_s"] < 0.5 else "stale (1 s + 0.5 s lag)"
    part_b = aggregate(stale_rows, ["policy", "metrics"], METRICS)
    md = "## Experiment 01 — routing policies (4×H100, Llama-3.1-8B, shared-prefix chat)\n\n"
    md += table(part_a, COLS, ["qps", "policy"]) + "\n\n### Part B — metric staleness at 100 req/s\n\n"
    md += table(part_b, COLS, ["policy", "metrics"]) + "\n"
    write_markdown("01_routing", md)
    save("01_routing", {"rows": rows, "stale_rows": stale_rows, "part_a": part_a, "part_b": part_b})


if __name__ == "__main__":
    main()
