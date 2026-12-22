"""Experiment 02 — Flow control under overload: priority isolation and token fairness (DES).

Question: when offered load exceeds capacity, does holding requests in the EPP (instead of
in each model server's FIFO) protect critical traffic, and is tenant fairness fair in *work*?

Setup:
  * 2 x H100-SXM, Llama-3.1-8B. Open-loop Poisson arrivals, unique prompts (no caching).
  * Tenants: critical (objective=critical, 4 req/s, ~500-token prompts, 100 out, SLO 500 ms),
    noisy (standard, 9 req/s, ~3k-token prompts, 300 out), polite (standard, 10 req/s,
    ~300-token prompts, 100 out), batch (objective=batch, 22 req/s, ~1k prompts, 200 out).
    The "no flow control" row shows the pool cannot keep up (queues grow for the whole run).
  * Configs: no flow control (everything goes straight to the model servers' queues);
    flow control with request-count DRR (ablation); flow control with token-cost DRR
    (default). Utilization saturation detector with upstream defaults, 30 s queue TTL.
  * 60 s per run, first 10 s excluded, seeds 1-3.
"""

from __future__ import annotations

import random

import numpy as np
from _common import SEEDS, aggregate, run_grid, save, table, write_markdown

from llmd_lite.epp.flow_control import SaturationConfig
from llmd_lite.sim import PodConfig, SimCluster, make_epp, poisson_requests, run_virtual, text_of

DURATION, WARMUP = 60.0, 10.0
TENANTS = {
    # name: (objective, rate, prompt_words, max_tokens, ttft_slo_ms)
    "critical": ("critical", 4.0, 250, 100, 500.0),
    "noisy": ("standard", 9.0, 1500, 300, 3000.0),
    "polite": ("standard", 10.0, 150, 100, 3000.0),
    "batch": ("batch", 22.0, 500, 200, 60_000.0),
}
CONFIGS = {
    "no flow control": SaturationConfig(queue_depth_threshold=1e9, kv_cache_util_threshold=1e9, metrics_staleness_s=1e9),
    "flow control, request-RR fairness": SaturationConfig(drr_cost="requests", max_queued_requests=4096),
    "flow control, token-DRR fairness": SaturationConfig(max_queued_requests=4096),
}


def run(config: str, seed: int) -> dict[str, float]:
    async def main() -> dict[str, float]:
        epp = make_epp(saturation=CONFIGS[config])
        cluster = SimCluster(epp, seed=seed)
        for i in range(2):
            cluster.add_pod(PodConfig(pod_id=f"h100-{i}"))
        await cluster.start()
        for idx, (name, (objective, rate, words, max_tokens, slo)) in enumerate(TENANTS.items()):

            def make(rng: random.Random, i: int, *, name=name, objective=objective, words=words, mt=max_tokens, slo=slo):
                return {
                    "prompt": f"[{name} {i}] " + text_of(rng, int(rng.uniform(0.8, 1.2) * words)),
                    "max_tokens": mt,
                    "tenant": name,
                    "objective": objective,
                    "slo_ttft_ms": slo,
                }

            cluster.spawn(poisson_requests(cluster, rate=rate, duration_s=DURATION, rng=random.Random(seed * 97 + idx), make=make))
        await cluster.drain()
        await cluster.stop()
        out: dict[str, float] = {}
        rs = [r for r in cluster.results if r.arrival >= WARMUP]
        served_tokens = {}
        for name, (_, _, _, _, slo) in TENANTS.items():
            mine = [r for r in rs if r.tenant == name]
            ok = [r for r in mine if not r.shed and r.status == 200 and r.output_tokens > 0]
            out[f"{name}_slo"] = sum(1 for r in ok if r.e2e_ttft_ms <= slo) / max(1, len(mine))
            out[f"{name}_ttft_p90"] = float(np.percentile([r.e2e_ttft_ms for r in ok], 90)) if ok else float("nan")
            out[f"{name}_shed"] = sum(1 for r in mine if r.shed) / max(1, len(mine))
            served_tokens[name] = sum(r.prompt_tokens + r.output_tokens for r in ok)
        std = served_tokens["noisy"] + served_tokens["polite"]
        out["noisy_token_share"] = served_tokens["noisy"] / max(1, std)
        return out

    return run_virtual(main())


def main() -> None:
    rows = run_grid(run, [{"config": c, "seed": s} for c in CONFIGS for s in SEEDS])
    metrics = [f"{t}_{m}" for t in TENANTS for m in ("slo", "ttft_p90", "shed")] + ["noisy_token_share"]
    aggs = aggregate(rows, ["config"], metrics)
    md = "## Experiment 02 — flow control under sustained overload (2×H100, Llama-3.1-8B)\n\n"
    md += "TTFT-SLO attainment and p90 TTFT (ms) per tenant:\n\n"
    md += table(
        aggs,
        [
            ("critical_slo", "critical SLO", 2),
            ("critical_ttft_p90", "critical p90", 0),
            ("polite_slo", "polite SLO", 2),
            ("polite_ttft_p90", "polite p90", 0),
            ("noisy_slo", "noisy SLO", 2),
            ("batch_shed", "batch shed", 2),
            ("noisy_token_share", "noisy share of std tokens", 2),
        ],
        ["config"],
    )
    write_markdown("02_flow_control", md + "\n")
    save("02_flow_control", {"rows": rows, "aggregate": aggs})


if __name__ == "__main__":
    main()
