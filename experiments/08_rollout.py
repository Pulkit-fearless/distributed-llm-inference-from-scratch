"""Experiment 08 — Lockstep P/D rollout under a 50/50 canary (DES).

Question: during a v1 -> v2 rollout of a P/D deployment, can a request's prefill and decode
land on different model revisions, and what happens if they do?

Setup: 2 prefill + 2 decode pods per revision (8 x H100, Llama-3.1-8B), a 50/50 canary
(revision chosen per request by the rollout controller and carried as
`x-llm-d-disagg-revision`), 600 long prompts. With the lockstep filter (default) the prefill
pod is restricted to the decode pod's revision. Ablation: the filter removed from the
prefill stage. Because block hashes are seeded with model@revision, a decode pod also
refuses KV computed by another revision and recomputes it (the "kv refused" column), so a
cross-revision pairing costs latency instead of silently corrupting output.
"""

from __future__ import annotations

import asyncio
import random

from _common import SEEDS, aggregate, run_grid, save, table, write_markdown

from llmd_lite.autoscaler.rollout import DisaggregatedSetController
from llmd_lite.protocol.types import PodRole, PodSpec, RoutingMode
from llmd_lite.sim import PodConfig, SimCluster, make_epp, run_virtual, text_of


def run(variant: str, seed: int) -> dict[str, float]:
    async def main() -> dict[str, float]:
        epp = make_epp(routing_mode=RoutingMode.PD_DISAGG)
        epp.disagg_handler.enforce_lockstep = variant == "lockstep filter (default)"
        cluster = SimCluster(epp, seed=seed)
        ctrl = DisaggregatedSetController()
        for rev in ("v1", "v2"):
            for i in range(2):
                for role in (PodRole.PREFILL, PodRole.DECODE):
                    pid = f"{role.value}-{rev}-{i}"
                    cluster.add_pod(PodConfig(pod_id=pid, role=role, model_revision=rev))
                    ctrl.register_pod(PodSpec(pod_id=pid, url="sim://", role=role, model_revision=rev))
        assert ctrl.set_canary_weight("v2", 0.5)
        await cluster.start()
        rng = random.Random(seed)
        for i in range(600):
            cluster.spawn(
                cluster.request(
                    prompt=f"[{i}] " + text_of(rng, 800), max_tokens=32, model_revision=ctrl.select_revision_for_request()
                )
            )
            await asyncio.sleep(rng.expovariate(20.0))
        await cluster.drain()
        rev_of = {pid: e.spec.model_revision for pid, e in cluster.engines.items()}
        pd = [r for r in cluster.results if r.prefill_pod_id]
        cross = sum(1 for r in pd if rev_of[r.prefill_pod_id] != rev_of[r.pod_id])
        refused = sum(e.transfers_refused for e in cluster.engines.values())
        await cluster.stop()
        return {
            "pd_requests": float(len(pd)),
            "cross_revision_pairs": float(cross),
            "kv_refused": float(refused),
            "v2_share": sum(1 for r in cluster.results if r.pod_id and rev_of[r.pod_id] == "v2") / len(cluster.results),
        }

    return run_virtual(main())


def main() -> None:
    variants = ("lockstep filter (default)", "no lockstep filter (ablation)")
    rows = run_grid(run, [{"variant": v, "seed": s} for v in variants for s in SEEDS])
    aggs = aggregate(rows, ["variant"], ["pd_requests", "cross_revision_pairs", "kv_refused", "v2_share"])
    md = "## Experiment 08 — lockstep P/D rollout, 50/50 canary, 600 requests\n\n"
    md += table(
        aggs,
        [
            ("pd_requests", "P/D requests", 0),
            ("cross_revision_pairs", "cross-revision P/D pairs", 1),
            ("kv_refused", "KV transfers refused", 1),
            ("v2_share", "v2 traffic share", 2),
        ],
        ["variant"],
    )
    write_markdown("08_rollout", md + "\n")
    save("08_rollout", {"rows": rows, "aggregate": aggs})


if __name__ == "__main__":
    main()
