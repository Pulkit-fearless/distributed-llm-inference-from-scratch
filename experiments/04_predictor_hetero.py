"""Experiment 04 — Heterogeneous pool (H100 + L40S) and the online latency predictor (DES).

Question: in a mixed pool, does adding a learned latency scorer help beyond queue/KV/prefix
signals, and how accurate is the online predictor?

Setup: 2 x H100-SXM + 2 x L40S, Llama-3.1-8B. Chat workload with heavier, more variable
turns (system ~800 tokens, user ~400 tokens lognormal, outputs ~150). Policies:
least-request; llm-d default (precise prefix); llmd-lite without the latency scorer
(ablation); llmd-lite (latency scorer weight 1, predictor trained online on proxy-measured
dispatch->first-token latency); llmd-lite with latency weight 4. Hypothesis tested by the
last variant: count-based load signals (running/waiting requests) are not comparable across
GPUs of different speed, so in a mixed pool the latency scorer needs more weight. 50 ms scrape, 60 s runs, first 10 s excluded, seeds 1-3.
The predictor's error is its rolling MAE on requests *before* it saw them (online).
"""

from __future__ import annotations

import random

from _common import SEEDS, aggregate, run_grid, save, table, write_markdown

from llmd_lite.epp.flow_control import SaturationConfig
from llmd_lite.epp.profiles import make_pipeline
from llmd_lite.protocol.types import GpuProfileName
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
POLICIES = {
    "least-request": ("least-request", {}),
    "llm-d default (precise)": ("llm-d-default", {}),
    "llmd-lite w/o latency scorer": ("llmd-lite", {"latency": 0.0}),
    "llmd-lite": ("llmd-lite", {}),
    "llmd-lite, latency weight 4": ("llmd-lite", {"latency": 4.0}),
}


def run(policy: str, qps: float, seed: int) -> dict[str, float]:
    profile, weights = POLICIES[policy]

    async def main() -> dict[str, float]:
        epp = make_epp(saturation=NO_FC)
        epp.pipeline = make_pipeline(profile, epp, seed=seed, weights=weights)
        cluster = SimCluster(epp, seed=seed)
        for i in range(2):
            cluster.add_pod(PodConfig(pod_id=f"h100-{i}", gpu=GpuProfileName.H100_SXM))
            cluster.add_pod(PodConfig(pod_id=f"l40s-{i}", gpu=GpuProfileName.L40S))
        await cluster.start()
        wl = ChatWorkload(qps=qps, duration_s=DURATION, system_words=400, user_words_mean=200, out_tokens_mean=150)
        await drive_chat(cluster, wl, random.Random(seed))
        await cluster.drain()
        out = summarize(cluster.results, slo_ttft_ms=1000, slo_tpot_ms=50, duration_s=DURATION, warmup_s=WARMUP)
        ok = [r for r in cluster.results if r.arrival >= WARMUP and r.pod_id]
        on_l40s = sum(r.prompt_tokens + r.output_tokens for r in ok if r.pod_id.startswith("l40s"))
        out["l40s_token_share"] = on_l40s / max(1, sum(r.prompt_tokens + r.output_tokens for r in ok))
        st = epp.predictor.stats()
        out["pred_ttft_mae_ms"] = float(st["rolling_ttft_mae_ms"] or 0.0)
        out["pred_tpot_mae_ms"] = float(st["rolling_tpot_mae_ms"] or 0.0)
        await cluster.stop()
        return out

    return run_virtual(main())


def main() -> None:
    rows = run_grid(run, [{"policy": p, "qps": q, "seed": s} for q in (30.0, 50.0) for p in POLICIES for s in SEEDS])
    metrics = ["goodput_rps", "slo_attainment", "ttft_p90", "tpot_p90", "l40s_token_share", "pred_ttft_mae_ms", "pred_tpot_mae_ms"]
    aggs = aggregate(rows, ["qps", "policy"], metrics)
    md = "## Experiment 04 — heterogeneous pool (2×H100 + 2×L40S), SLO TTFT 1 s / TPOT 50 ms\n\n"
    md += table(
        aggs,
        [
            ("goodput_rps", "goodput (req/s)", 1),
            ("slo_attainment", "SLO attainment", 2),
            ("ttft_p90", "TTFT p90 (ms)", 0),
            ("tpot_p90", "TPOT p90 (ms)", 1),
            ("l40s_token_share", "L40S token share", 2),
            ("pred_ttft_mae_ms", "predictor TTFT MAE (ms)", 1),
        ],
        ["qps", "policy"],
    )
    write_markdown("04_predictor_hetero", md + "\n")
    save("04_predictor_hetero", {"rows": rows, "aggregate": aggs})


if __name__ == "__main__":
    main()
