"""Experiment 05 (Milestone 5): P/D Disaggregation, Routing Sidecar, RDMA vs. TCP & Decider Bypass.

Thesis:
1. **Monolithic vs. P/D Disaggregation**: When long-prompt prefills share a GPU with ongoing
   decode requests, compute-heavy prefills stall decode iterations (TPOT spikes!). Disaggregating
   into dedicated Prefill + Decode pools orchestrated by the Decode Routing Sidecar eliminates
   prefill-on-decode interference.
2. **RDMA vs. TCP Crossover**: High-bandwidth RDMA (45 GB/s) transfers KV tensors in a few ms,
   whereas TCP (2.5 GB/s) pays a steep transfer tax that shifts the crossover point higher.
3. **DisaggDecider Bypass (Pick D First)**: When the chosen Decode pod already caches >= 70%
   of the prompt OR the prompt is short (< crossover), EPP skips Prefill (`skip_prefill=True`)!
"""

from __future__ import annotations

import asyncio

import httpx
import numpy as np

from llmd_lite.cluster import start_sim_cluster
from llmd_lite.protocol.types import GpuProfileName, RoutingMode
from llmd_lite.workers.gpu_profiles import compute_kv_transfer_ms, get_gpu_profile


async def run_mixed_workload(mode: str, transport: str = "rdma") -> dict[str, float]:
    if mode == "monolithic":
        cfgs = [
            {"pod_id": "mono-0", "role": "monolithic", "gpu_profile": "h100_sxm", "gpu_capacity_blocks": 1024},
            {"pod_id": "mono-1", "role": "monolithic", "gpu_profile": "h100_sxm", "gpu_capacity_blocks": 1024},
        ]
        rmode = RoutingMode.MONOLITHIC
    else:
        cfgs = [
            {"pod_id": "prefill-0", "role": "prefill", "gpu_profile": "h100_sxm", "transport": transport, "gpu_capacity_blocks": 1024},
            {"pod_id": "decode-0", "role": "decode", "gpu_profile": "h100_sxm", "transport": transport, "gpu_capacity_blocks": 1024},
        ]
        rmode = RoutingMode.PD_DISAGG

    cluster = await start_sim_cluster(
        worker_configs=cfgs,
        routing_mode=rmode,
        time_scale=0.05,
    )

    long_prompt = ("Explain paged KV attention and disaggregation tradeoffs in detail. " * 140)
    decode_prompt = ("Write a structured checklist for deploying distributed inference. " * 30)

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            async def _heavy_prefill(i: int) -> dict[str, float]:
                r = await client.post(
                    f"{cluster.proxy_url}/v1/completions",
                    json={"prompt": f"Job {i}: {long_prompt}", "max_tokens": 8},
                )
                assert r.status_code == 200
                meta = r.json()["llmd_meta"]
                return {"ttft": float(meta["ttft_ms"]), "tpot": float(meta["tpot_ms"])}

            async def _long_decode(i: int) -> dict[str, float]:
                r = await client.post(
                    f"{cluster.proxy_url}/v1/completions",
                    json={"prompt": f"Stream {i}: {decode_prompt}", "max_tokens": 24},
                )
                assert r.status_code == 200
                meta = r.json()["llmd_meta"]
                return {"ttft": float(meta["ttft_ms"]), "tpot": float(meta["tpot_ms"])}

            # Run concurrent long prefills alongside streaming decodes
            decode_tasks = [asyncio.create_task(_long_decode(i)) for i in range(4)]
            prefill_tasks = [asyncio.create_task(_heavy_prefill(i)) for i in range(4)]
            dec_res = await asyncio.gather(*decode_tasks)
            pre_res = await asyncio.gather(*prefill_tasks)

            # Test Decider Bypass on P/D mode: short prompt AND repeated cached prompt!
            short_skip = 0
            cached_skip = 0
            if mode == "pd_disagg":
                r_short = await client.post(
                    f"{cluster.proxy_url}/v1/completions",
                    json={"prompt": "Hello world!", "max_tokens": 8},
                )
                if r_short.headers.get("x-llmd-skip-prefill") == "true":
                    short_skip = 1

                # Repeat a prompt that decode-0 just cached via Phase 2 transfer!
                await asyncio.sleep(0.08)
                r_cached = await client.post(
                    f"{cluster.proxy_url}/v1/completions",
                    json={"prompt": f"Job 0: {long_prompt}", "max_tokens": 8},
                )
                if r_cached.headers.get("x-llmd-skip-prefill") == "true":
                    cached_skip = 1
    finally:
        await cluster.stop()

    return {
        "decode_p90_tpot_ms": round(float(np.percentile([x["tpot"] for x in dec_res], 90)), 2),
        "prefill_p90_ttft_ms": round(float(np.percentile([x["ttft"] for x in pre_res], 90)), 2),
        "short_skip": float(short_skip),
        "cached_skip": float(cached_skip),
    }


async def main() -> None:
    print("=== Experiment 05: P/D Disaggregation, Sidecar 2-Phase Handoff & RDMA vs TCP ===")

    mono = await run_mixed_workload("monolithic")
    pd_rdma = await run_mixed_workload("pd_disagg", transport="rdma")
    pd_tcp = await run_mixed_workload("pd_disagg", transport="tcp")

    print(
        f"  Monolithic (2 GPU)    | Decode P90 TPOT={mono['decode_p90_tpot_ms']:6.2f}ms | "
        f"Prefill P90 TTFT={mono['prefill_p90_ttft_ms']:6.1f}ms"
    )
    print(
        f"  P/D Disagg (RDMA)     | Decode P90 TPOT={pd_rdma['decode_p90_tpot_ms']:6.2f}ms | "
        f"Prefill P90 TTFT={pd_rdma['prefill_p90_ttft_ms']:6.1f}ms | "
        f"short_bypass={int(pd_rdma['short_skip'])}, cached_bypass={int(pd_rdma['cached_skip'])}"
    )
    print(
        f"  P/D Disagg (TCP)      | Decode P90 TPOT={pd_tcp['decode_p90_tpot_ms']:6.2f}ms | "
        f"Prefill P90 TTFT={pd_tcp['prefill_p90_ttft_ms']:6.1f}ms"
    )

    # Analytical RDMA vs TCP transfer comparison for 2,048 tokens on H100
    h100 = get_gpu_profile(GpuProfileName.H100_SXM)
    rdma_ms, kv_bytes = compute_kv_transfer_ms(h100, num_tokens=2048, transport="rdma")
    tcp_ms, _ = compute_kv_transfer_ms(h100, num_tokens=2048, transport="tcp")
    print(
        f"  KV Transfer (2048 tok, {kv_bytes / 1e6:.0f} MB): RDMA={rdma_ms:.1f}ms vs TCP={tcp_ms:.1f}ms "
        f"({tcp_ms / rdma_ms:.1f}x slower over TCP)"
    )

    assert pd_rdma["decode_p90_tpot_ms"] < mono["decode_p90_tpot_ms"], "P/D must reduce Decode TPOT stalls"
    assert pd_rdma["short_skip"] == 1 and pd_rdma["cached_skip"] == 1, "DisaggDecider must skip P on short & cached prompts"
    assert rdma_ms < tcp_ms
    print("PASS: P/D disaggregation cuts Decode TPOT stalls, RDMA beats TCP, and Decider skips P cleanly.")


if __name__ == "__main__":
    asyncio.run(main())
