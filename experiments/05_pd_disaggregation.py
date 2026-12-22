"""Experiment 05 — P/D disaggregation vs monolithic serving on long prompts (DES).

Question: does splitting prefill and decode onto different GPUs help, compared against a
fair monolithic baseline (including a smaller chunked-prefill budget, the standard knob for
the same TPOT problem), and what does the KV transport cost?

Nothing here hard-codes a disaggregation benefit: every pod runs the same roofline
iteration model; decode TPOT rises in monolithic mode only because prompt chunks share
iterations with decoding sequences (prefill/decode interference emerges from batching).

Setup: 4 x H100-SXM, Llama-3.1-8B. Open-loop Poisson arrivals of unique prompts (~3k tokens,
lognormal) with ~256 output tokens (lognormal, max 1024). Configs:
  mono-4 (budget 2048), mono-4 (budget 512), P/D 1P+3D RDMA, P/D 2P+2D RDMA, P/D 2P+2D TCP.
KV transfer = 0.05 ms + bytes / 45 GB/s (RDMA) or 0.5 ms + bytes / 2.5 GB/s (TCP);
Llama-3.1-8B KV is 128 KiB/token, i.e. ~390 MB for a 3k-token prompt.
Goodput is reported for two SLOs, because the answer depends on it: TTFT <= 2 s with
TPOT <= 25 ms (relaxed) and with TPOT <= 12 ms (tight). 90 s runs, first 15 s excluded,
seeds 1-3.
"""

from __future__ import annotations

import random

from _common import SEEDS, aggregate, run_grid, save, table, write_markdown

from llmd_lite.epp.flow_control import SaturationConfig
from llmd_lite.protocol.types import GpuProfileName, PodRole, RoutingMode
from llmd_lite.sim import (
    PodConfig,
    SimCluster,
    make_epp,
    poisson_requests,
    run_virtual,
    summarize,
    text_of,
)
from llmd_lite.sim.workload import lognormal_int
from llmd_lite.workers.gpu_profiles import LLAMA_3_8B, get_gpu_profile, kv_transfer_ms

DURATION, WARMUP = 90.0, 15.0
SLO_TTFT, SLO_TPOT, SLO_TPOT_TIGHT = 2000.0, 25.0, 12.0
NO_FC = SaturationConfig(queue_depth_threshold=1e9, kv_cache_util_threshold=1e9, metrics_staleness_s=1e9)
CONFIGS = {
    "mono-4, budget 2048": ("mono", 4, 0, "rdma", 2048),
    "mono-4, budget 512": ("mono", 4, 0, "rdma", 512),
    "P/D 1P+3D, RDMA": ("pd", 1, 3, "rdma", 2048),
    "P/D 2P+2D, RDMA": ("pd", 2, 2, "rdma", 2048),
    "P/D 2P+2D, TCP": ("pd", 2, 2, "tcp", 2048),
}


def run(config: str, qps: float, seed: int) -> dict[str, float]:
    kind, a, b, transport, budget = CONFIGS[config]

    async def main() -> dict[str, float]:
        mode = RoutingMode.PD_DISAGG if kind == "pd" else RoutingMode.MONOLITHIC
        epp = make_epp(routing_mode=mode, saturation=NO_FC)
        cluster = SimCluster(epp, seed=seed)
        if kind == "mono":
            for i in range(a):
                cluster.add_pod(PodConfig(pod_id=f"mono-{i}", max_batched_tokens=budget))
        else:
            for i in range(a):
                cluster.add_pod(PodConfig(pod_id=f"prefill-{i}", role=PodRole.PREFILL, transport=transport))
            for i in range(b):
                cluster.add_pod(PodConfig(pod_id=f"decode-{i}", role=PodRole.DECODE, transport=transport))
        await cluster.start()

        def make(rng: random.Random, i: int) -> dict[str, object]:
            return {
                "prompt": f"[doc {seed}-{i}] " + text_of(rng, lognormal_int(rng, 1500, 0.4, 200, 4000)),
                "max_tokens": lognormal_int(rng, 256, 0.6, 16, 1024),
            }

        await poisson_requests(cluster, rate=qps, duration_s=DURATION, rng=random.Random(seed), make=make)
        await cluster.drain()
        out = summarize(cluster.results, slo_ttft_ms=SLO_TTFT, slo_tpot_ms=SLO_TPOT, duration_s=DURATION, warmup_s=WARMUP)
        tight = summarize(cluster.results, slo_ttft_ms=SLO_TTFT, slo_tpot_ms=SLO_TPOT_TIGHT, duration_s=DURATION, warmup_s=WARMUP)
        out["goodput_tight"] = tight["goodput_rps"]
        ok = [r for r in cluster.results if r.arrival >= WARMUP and r.output_tokens > 0]
        out["remote_prefill_frac"] = sum(1 for r in ok if r.prefill_pod_id) / max(1, len(ok))
        await cluster.stop()
        return out

    return run_virtual(main())


def main() -> None:
    rows = run_grid(run, [{"config": c, "qps": q, "seed": s} for q in (6.0, 12.0, 18.0) for c in CONFIGS for s in SEEDS])
    metrics = ["goodput_rps", "goodput_tight", "ttft_p50", "ttft_p90", "tpot_p50", "tpot_p90", "remote_prefill_frac"]
    aggs = aggregate(rows, ["qps", "config"], metrics)
    hw = get_gpu_profile(GpuProfileName.H100_SXM)
    rdma, nbytes = kv_transfer_ms(hw, LLAMA_3_8B, num_tokens=3000, transport="rdma")
    tcp, _ = kv_transfer_ms(hw, LLAMA_3_8B, num_tokens=3000, transport="tcp")
    md = "## Experiment 05 — P/D disaggregation vs monolithic (4×H100, ~3k-token prompts)\n\n"
    md += table(
        aggs,
        [
            ("goodput_rps", "goodput, TPOT≤25 ms", 2),
            ("goodput_tight", "goodput, TPOT≤12 ms", 2),
            ("ttft_p50", "TTFT p50 (ms)", 0),
            ("ttft_p90", "TTFT p90 (ms)", 0),
            ("tpot_p50", "TPOT p50 (ms)", 1),
            ("tpot_p90", "TPOT p90 (ms)", 1),
        ],
        ["qps", "config"],
    )
    md += (
        f"\n\nAnalytic KV transfer for a 3,000-token prompt ({nbytes / 1e6:.0f} MB): "
        f"RDMA {rdma:.1f} ms vs TCP {tcp:.1f} ms.\n"
    )
    write_markdown("05_pd_disaggregation", md)
    save("05_pd_disaggregation", {"rows": rows, "aggregate": aggs})


if __name__ == "__main__":
    main()
