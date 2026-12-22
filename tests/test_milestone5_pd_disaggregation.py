"""P/D decider + sidecar handoff, roofline physics, and live-MLX cache/P-D correctness."""

from __future__ import annotations

import asyncio
import os

import httpx
import pytest

from llmd_lite.cluster import start_sim_cluster
from llmd_lite.epp.disagg import DisaggDecider
from llmd_lite.protocol.types import GpuProfileName, KVTransferParams, PodRole, PodSpec, RoutingMode
from llmd_lite.workers.gpu_profiles import LLAMA_3_8B, get_gpu_profile, step_time_ms

QWEN = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


def test_disagg_decider_uses_uncached_token_threshold() -> None:
    d = DisaggDecider()
    # 1000-token prompt, 900 cached on decode -> 100 uncached < 128 -> prefill locally.
    assert d.should_disaggregate(prompt_tokens=1000, decode_cached_tokens=900, transport="rdma")[0] is False
    assert d.should_disaggregate(prompt_tokens=40, decode_cached_tokens=0, transport="rdma")[0] is False
    # 300 uncached tokens: worth a remote prefill over RDMA, not over TCP (higher crossover).
    assert d.should_disaggregate(prompt_tokens=300, decode_cached_tokens=0, transport="rdma")[0] is True
    assert d.should_disaggregate(prompt_tokens=300, decode_cached_tokens=0, transport="tcp")[0] is False


def test_roofline_interference_and_compute_conservation_emerge() -> None:
    hw, m = get_gpu_profile(GpuProfileName.H100_SXM), LLAMA_3_8B
    decode_only = step_time_ms(hw, m, [(1, 1024)] * 32)
    with_prefill = step_time_ms(hw, m, [(1, 1024)] * 32 + [(2016, 0)])
    assert with_prefill > 4 * decode_only  # decodes sharing a step with a big chunk stall
    one = step_time_ms(hw, m, [(1024, 0)]) - hw.overhead_ms
    four = step_time_ms(hw, m, [(1024, 0)] * 4) - hw.overhead_ms
    assert four >= 3.9 * one  # 4 prompts cannot finish faster than 4x one (compute-bound)
    # Decode is memory-bound: 8x the batch costs far less than 8x the time.
    assert step_time_ms(hw, m, [(1, 512)] * 8) < 1.5 * step_time_ms(hw, m, [(1, 512)])


@pytest.mark.asyncio
async def test_pd_disaggregation_sidecar_two_phase_and_sse() -> None:
    cluster = await start_sim_cluster(
        worker_configs=[
            {"pod_id": "prefill-0", "role": "prefill", "transport": "rdma"},
            {"pod_id": "decode-0", "role": "decode", "transport": "rdma"},
        ],
        routing_mode=RoutingMode.PD_DISAGG,
        time_scale=0.005,
    )
    long_prompt = "Disaggregated prefill and decode removes colocation TPOT jitter. " * 60
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r1 = await client.post(f"{cluster.proxy_url}/v1/completions", json={"prompt": long_prompt, "max_tokens": 6})
            assert r1.status_code == 200
            assert r1.headers.get("x-llmd-prefill-pod") == "prefill-0"
            assert r1.headers.get("x-llmd-selected-pod") == "decode-0"
            meta = r1.json()["llmd_meta"]
            assert meta["mode"] == "pd_decode" and meta["transfer_ms"] > 0
            assert r1.json()["usage"]["completion_tokens"] == 6
            assert cluster.sidecars["decode-0"][0].disagg_requests == 1

            await asyncio.sleep(0.15)  # decode's BlockStored events reach the index
            r2 = await client.post(f"{cluster.proxy_url}/v1/completions", json={"prompt": long_prompt, "max_tokens": 4})
            assert r2.status_code == 200 and r2.headers.get("x-llmd-skip-prefill") == "true"
            assert cluster.sidecars["decode-0"][0].bypass_requests == 1

            lines: list[str] = []
            async with client.stream(
                "POST",
                f"{cluster.proxy_url}/v1/completions",
                json={"prompt": "Fresh stream: " + long_prompt, "max_tokens": 5, "stream": True},
            ) as resp:
                assert resp.status_code == 200
                lines = [ln async for ln in resp.aiter_lines() if ln.startswith("data: ")]
            assert lines[-1] == "data: [DONE]" and len(lines) == 6
            assert cluster.epp.flow_controller.in_flight_count == 0
    finally:
        await cluster.stop()


# ----------------------------------------------------------------------------- live MLX


def _mlx_or_skip():
    from llmd_lite.workers.mlx_engine import MLX_AVAILABLE

    if not MLX_AVAILABLE:
        pytest.skip("mlx-lm not installed (uv sync --extra mlx)")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import mlx_lm

    try:
        return mlx_lm.load(QWEN)
    except Exception as exc:  # model not in the local cache
        pytest.skip(f"{QWEN} not available locally: {exc}")


@pytest.fixture(scope="module")
def mlx_model():
    return _mlx_or_skip()


def _engine(mt, pid: str, role: PodRole = PodRole.MONOLITHIC):
    from llmd_lite.workers.mlx_engine import MlxWorkerEngine

    return MlxWorkerEngine(PodSpec(pod_id=pid, url="http://x", role=role, model_name=QWEN), model_and_tokenizer=mt, bind_zmq=False)


def _gen(eng, ids, n, **kw):
    return eng._executor.submit(eng.generate_tokens, ids, n, **kw).result()


def test_mlx_cached_prefix_output_equals_uncached(mlx_model) -> None:
    a, ref = _engine(mlx_model, "a"), _engine(mlx_model, "ref")
    try:
        pp = a.prompt_processor
        turn1 = [{"role": "system", "content": "You are terse. " * 8}, {"role": "user", "content": "What is a KV cache?"}]
        turn2 = turn1 + [{"role": "assistant", "content": "A cache."}, {"role": "user", "content": "And prefix reuse?"}]
        p1, p2 = pp.encode(pp.render_chat(turn1)), pp.encode(pp.render_chat(turn2))
        want1 = _gen(ref, p1, 20, use_cache=False)["output_ids"]
        want2 = _gen(ref, p2, 20, use_cache=False)["output_ids"]
        cold = _gen(a, p1, 20)
        assert cold["cached_tokens"] == 0 and cold["output_ids"] == want1
        repeat = _gen(a, p1, 20)
        assert repeat["cached_tokens"] > 0 and repeat["output_ids"] == want1
        extend = _gen(a, p2, 20)  # partial-prefix hit: shares turn-1 blocks, then diverges
        assert 0 < extend["cached_tokens"] < len(p2) and extend["output_ids"] == want2
        # Everything the worker advertises is servable: every GPU block is in the store index.
        snap = a.kv_snapshot()
        assert set(snap.gpu_blocks) == set(a._hashes(p2)[: len(p2) // 16]) | set(a._hashes(p1)[: len(p1) // 16])
    finally:
        a.close()
        ref.close()


def test_mlx_pd_handoff_feeds_only_first_token(mlx_model) -> None:
    p, d, ref = _engine(mlx_model, "p", PodRole.PREFILL), _engine(mlx_model, "d", PodRole.DECODE), _engine(mlx_model, "r")
    try:
        pp = p.prompt_processor
        ids = pp.encode(pp.render_chat([{"role": "user", "content": "Explain P/D disaggregation in one sentence."}]))
        want = _gen(ref, ids, 16, use_cache=False)["output_ids"]
        pre = _gen(p, ids, 1, prefill_only=True, use_cache=False)
        params = KVTransferParams(
            prefill_pod_id="p", prefill_url="x", num_tokens=len(ids), first_token_id=pre["output_ids"][0],
            kv_namespace=p.namespace, finished=pre["finish_reason"] == "stop",
        )
        out = _gen(d, ids, 16, transfer=params, transfer_path=pre["transfer_path"], use_cache=False)
        assert out["mode"] == "mlx_pd_decode" and out["output_ids"] == want
        bad = params.model_copy(update={"kv_namespace": "other-model@v9"})
        out_bad = _gen(d, ids, 16, transfer=bad, transfer_path=pre["transfer_path"], use_cache=False)
        assert out_bad.get("kv_namespace_mismatch") and out_bad["output_ids"] == want  # recomputed
    finally:
        for e in (p, d, ref):
            e.close()


@pytest.mark.asyncio
async def test_mlx_generation_does_not_block_the_event_loop(mlx_model) -> None:
    from llmd_lite.protocol.types import CompletionRequest

    eng = _engine(mlx_model, "loop")
    ticks = 0
    stop = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            await asyncio.sleep(0.005)

    t = asyncio.create_task(ticker())
    try:
        chunks = [c async for c in eng.generate_stream(CompletionRequest(prompt="Count to twenty: 1, 2,", max_tokens=48))]
        assert chunks[-1].is_final and len(chunks) >= 2
        assert ticks >= 5  # metrics/routing coroutines kept running during generation
    finally:
        stop.set()
        await t
        await eng.aclose()


def test_sim_block_manager_invariants_under_memory_pressure() -> None:
    """Fuzz: shared prefixes, CPU reloads, preemption and P/D imports on a tiny KV cache."""
    import random

    from llmd_lite.protocol.types import CompletionRequest
    from llmd_lite.sim.virtual_loop import run_virtual
    from llmd_lite.workers.sim_engine import SimWorkerEngine

    async def main() -> None:
        eng = SimWorkerEngine(
            PodSpec(pod_id="fz", url="sim://fz"),
            gpu_capacity_blocks=120,
            cpu_capacity_blocks=200,
            max_num_seqs=16,
            max_batched_tokens=512,
            bind_zmq=False,
        )
        bm = eng.ranks[0].bm
        rng = random.Random(0)
        bases = [" ".join(rng.choice(["alpha", "beta", "gamma", "delta"]) for _ in range(rng.randint(50, 300))) for _ in range(6)]
        done = 0

        async def one(i: int) -> None:
            nonlocal done
            prompt = rng.choice(bases) + f" q{i} " + "x " * rng.randint(0, 80)
            async for _ in eng.generate_stream(CompletionRequest(prompt=prompt, max_tokens=rng.randint(1, 60))):
                bm.check_invariants()
            done += 1

        tasks = []
        for i in range(250):
            tasks.append(asyncio.create_task(one(i)))
            if i % 40 == 0:
                bm.check_invariants()
            await asyncio.sleep(rng.expovariate(200.0))
        await asyncio.gather(*tasks)
        bm.check_invariants()
        assert done == 250 and bm.in_use == 0  # everything released
        await eng.aclose()

    run_virtual(main())
