"""Experiment 06 — SLO-aware autoscaling on a load ramp with cold starts (DES).

Question: does llm-d's SLO-aware KEDA control law (hysteresis 0.40-0.55, ready-replica
credit, asymmetric HPA behaviour) track a ramp better than a naive latency ratio rule, and
does it matter *where* latency is measured?

Setup: L40S pods (Llama-3.1-8B; ~8 req/s each at this workload), open-loop Poisson arrivals
of independent requests (~1k-token prompts, ~200 output tokens). Offered load: 4 req/s for
2 min, linear ramp to 40 req/s by minute 10, hold to minute 15, ramp down to 4 req/s by
minute 20, hold to minute 25. New pods need 100 s to become ready (llm-d's guide reports
~100 s after its warm-up patch; ~2 min 15 s without). Flow control is ON, so overload shows
up as EPP queueing. The autoscaler runs every 15 s on a 60 s window; replicas 1..12.
Policies:
  * llm-d law, EPP signal: pool P90 of proxy-measured TTFT (incl. EPP queue time) and TPOT.
  * llm-d law, worker signal: same law fed by the pods' own P90 TTFT (excludes time spent
    queued in the EPP) — the signal the previous version of this project used.
  * naive ratio rule: desired = ceil(n * s), 10 % tolerance, no credit, EPP signal.
  * static 6 / static 8 replicas.
SLO: TTFT <= 1 s, TPOT <= 60 ms. Seeds 1-3. GPU-hours count provisioned (incl. warming) pods.
"""

from __future__ import annotations

import asyncio
import random

import numpy as np
from _common import SEEDS, aggregate, run_grid, save, table, write_markdown

from llmd_lite import clock
from llmd_lite.autoscaler.slo_autoscaler import (
    AutoscalerConfig,
    LatencyRatioAutoscaler,
    SLOAwareAutoscaler,
)
from llmd_lite.protocol.types import GpuProfileName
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

SLO_TTFT, SLO_TPOT = 1000.0, 60.0
END = 1500.0
WARMUP_S = 100.0
POLICIES = ("llm-d law, EPP signal", "llm-d law, worker signal", "naive ratio rule", "static 6", "static 8")


def offered(t: float) -> float:
    if t < 120:
        return 4.0
    if t < 600:
        return 4.0 + 36.0 * (t - 120) / 480
    if t < 900:
        return 40.0
    if t < 1200:
        return 40.0 - 36.0 * (t - 900) / 300
    return 4.0


def run(policy: str, seed: int) -> dict[str, float]:
    async def main() -> dict[str, float]:
        epp = make_epp()
        cluster = SimCluster(epp, seed=seed)
        n0 = int(policy.split()[-1]) if policy.startswith("static") else 2
        counter = [0]

        def add(warm: float) -> None:
            cluster.add_pod(PodConfig(pod_id=f"l40s-{counter[0]}", gpu=GpuProfileName.L40S), warmup_s=warm)
            counter[0] += 1

        for _ in range(n0):
            add(0.0)
        await cluster.start()
        cfg = AutoscalerConfig(target_ttft_ms=SLO_TTFT, target_tpot_ms=SLO_TPOT, min_replicas=1, max_replicas=12)
        scaler = (
            LatencyRatioAutoscaler(cfg)
            if policy == "naive ratio rule"
            else SLOAwareAutoscaler(cfg)
            if policy.startswith("llm-d")
            else None
        )
        trace: list[tuple[float, int, int, float]] = []
        pod_seconds = [0.0]
        actions = [0]

        async def control_loop() -> None:
            while clock.now() < END:
                await asyncio.sleep(15.0)
                pod_seconds[0] += 15.0 * cluster.provisioned_pods
                if scaler is None:
                    continue
                if policy.endswith("worker signal"):
                    snaps = epp.data_layer.list_snapshots()
                    ttft = float(np.mean([s.metrics.p90_ttft_ms for s in snaps])) if snaps else 0.0
                    tpot = float(np.mean([s.metrics.p90_tpot_ms for s in snaps])) if snaps else 0.0
                else:
                    sig = epp.scaling_signals(60.0)
                    ttft, tpot = sig["p90_e2e_ttft_ms"], sig["p90_tpot_ms"]
                n, r = cluster.provisioned_pods, cluster.ready_pods
                d = scaler.evaluate(provisioned=n, ready=r, p90_ttft_ms=ttft, p90_tpot_ms=tpot, now=clock.now())
                trace.append((clock.now(), n, r, d.s_ma))
                if d.desired_replicas > n:
                    actions[0] += 1
                    for _ in range(d.desired_replicas - n):
                        add(WARMUP_S)
                elif d.desired_replicas < n:
                    actions[0] += 1
                    for _ in range(n - d.desired_replicas):
                        victim = next(iter(cluster.warming), None) or sorted(cluster.engines)[-1]
                        cluster.remove_pod(victim)

        def make(rng: random.Random, i: int) -> dict[str, object]:
            return {
                "prompt": f"[q {seed}-{i}] " + text_of(rng, lognormal_int(rng, 500, 0.5, 50, 2000)),
                "max_tokens": lognormal_int(rng, 200, 0.5, 16, 800),
                "slo_ttft_ms": SLO_TTFT,
            }

        cluster.spawn(control_loop())
        await poisson_requests(cluster, rate=offered, duration_s=END, rng=random.Random(seed), make=make)
        await cluster.drain()
        out = summarize(cluster.results, slo_ttft_ms=SLO_TTFT, slo_tpot_ms=SLO_TPOT, duration_s=END)
        out["gpu_hours"] = pod_seconds[0] / 3600.0
        out["peak_replicas"] = float(max([t[1] for t in trace], default=n0))
        out["scale_actions"] = float(actions[0])
        out["trace"] = trace  # type: ignore[assignment]
        await cluster.stop()
        return out

    return run_virtual(main())


def main() -> None:
    rows = run_grid(run, [{"policy": p, "seed": s} for p in POLICIES for s in SEEDS])
    metrics = ["slo_attainment", "ttft_p90", "tpot_p90", "shed_frac", "gpu_hours", "peak_replicas", "scale_actions"]
    aggs = aggregate(rows, ["policy"], metrics)
    md = "## Experiment 06 — autoscaling on a 4→40→4 req/s ramp, 100 s pod warm-up (L40S, Llama-3.1-8B)\n\n"
    md += table(
        aggs,
        [
            ("slo_attainment", "SLO attainment", 3),
            ("ttft_p90", "TTFT p90 (ms)", 0),
            ("shed_frac", "shed", 3),
            ("gpu_hours", "GPU-hours", 2),
            ("peak_replicas", "peak replicas", 1),
            ("scale_actions", "scale actions", 1),
        ],
        ["policy"],
    )
    write_markdown("06_autoscaling", md + "\n")
    save("06_autoscaling", {"rows": rows, "aggregate": aggs})


if __name__ == "__main__":
    main()
