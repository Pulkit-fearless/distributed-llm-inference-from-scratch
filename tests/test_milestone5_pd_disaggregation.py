"""Milestone 5 tests: P/D Disaggregation, DisaggDecider, Routing Sidecar 2-Phase Handoff & MLX Guard."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from llmd_lite.cluster import start_sim_cluster
from llmd_lite.epp.disagg import DisaggDecider
from llmd_lite.protocol.types import GpuProfileName, PodSpec, RoutingMode
from llmd_lite.workers.mlx_engine import MLX_AVAILABLE, MlxWorkerEngine


def test_disagg_decider_crossover_and_prefix_bypass() -> None:
    decider = DisaggDecider()

    # Decode already caches 80% -> skip prefill
    use_pd, reason = decider.should_disaggregate(
        prompt_tokens=1000, decode_prefix_hit_ratio=0.80, transport="rdma"
    )
    assert use_pd is False and "skip_prefill" in reason

    # Short prompt under RDMA threshold -> skip prefill
    use_pd, _ = decider.should_disaggregate(
        prompt_tokens=40, decode_prefix_hit_ratio=0.0, transport="rdma"
    )
    assert use_pd is False

    # Medium prompt (300 tokens): disagg on RDMA (>=128), skip on TCP (<512)!
    use_rdma, _ = decider.should_disaggregate(
        prompt_tokens=300, decode_prefix_hit_ratio=0.0, transport="rdma"
    )
    use_tcp, _ = decider.should_disaggregate(
        prompt_tokens=300, decode_prefix_hit_ratio=0.0, transport="tcp"
    )
    assert use_rdma is True
    assert use_tcp is False


@pytest.mark.asyncio
async def test_pd_disaggregation_sidecar_two_phase_and_sse() -> None:
    cluster = await start_sim_cluster(
        worker_configs=[
            {"pod_id": "prefill-0", "role": "prefill", "gpu_profile": "h100_sxm", "transport": "rdma"},
            {"pod_id": "decode-0", "role": "decode", "gpu_profile": "h100_sxm", "transport": "rdma"},
        ],
        routing_mode=RoutingMode.PD_DISAGG,
        time_scale=0.005,
    )
    long_prompt = "Disaggregated prefill and decode eliminates colocation TPOT jitter. " * 60
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            # 1. Long uncached prompt -> 2-phase P -> D handoff via Decode Routing Sidecar!
            r1 = await client.post(
                f"{cluster.proxy_url}/v1/completions",
                json={"prompt": long_prompt, "max_tokens": 6},
            )
            assert r1.status_code == 200
            assert r1.headers.get("x-llmd-prefill-pod") == "prefill-0"
            assert r1.headers.get("x-llmd-selected-pod") == "decode-0"
            assert r1.json()["llmd_meta"]["mode"] == "pd_decode"
            assert cluster.sidecars["decode-0"][0].disagg_requests == 1

            # 2. Repeat exact same prompt -> Decode now caches prefix -> skip Prefill!
            await asyncio.sleep(0.06)
            r2 = await client.post(
                f"{cluster.proxy_url}/v1/completions",
                json={"prompt": long_prompt, "max_tokens": 4},
            )
            assert r2.status_code == 200
            assert r2.headers.get("x-llmd-skip-prefill") == "true"
            assert cluster.sidecars["decode-0"][0].bypass_requests == 1

            # 3. Streaming SSE through P/D Routing Sidecar on fresh long prompt
            lines: list[str] = []
            async with client.stream(
                "POST",
                f"{cluster.proxy_url}/v1/completions",
                json={"prompt": "Fresh stream: " + long_prompt, "max_tokens": 5, "stream": True},
            ) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        lines.append(line)
            assert lines[-1] == "data: [DONE]"
            assert len(lines) == 6
    finally:
        await cluster.stop()


def test_mlx_backend_graceful_import_guard() -> None:
    if not MLX_AVAILABLE:
        spec = PodSpec(pod_id="mlx-0", url="http://127.0.0.1:8001", gpu_profile=GpuProfileName.M4_PRO)
        with pytest.raises(RuntimeError, match="uv sync --extra mlx"):
            MlxWorkerEngine(spec)
