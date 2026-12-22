"""Milestone 1 tests: Protocol hashing, Data Layer metrics scraping, Scorers, Pickers & Proxy<->EPP SSE."""

from __future__ import annotations

import httpx
import pytest

from llmd_lite.cluster import start_sim_cluster
from llmd_lite.epp.data_layer import parse_prometheus_metrics
from llmd_lite.epp.kv_index import PreciseKVIndexer
from llmd_lite.epp.scorers import (
    HealthyPodFilter,
    KVUtilScorer,
    MaxScorePicker,
    NoHitLRUScorer,
    PrefixCacheScorer,
    QueueDepthScorer,
    SchedulerPipeline,
    SessionAffinityScorer,
    TokenLoadScorer,
    WeightedRandomPicker,
    WeightedScorer,
)
from llmd_lite.protocol.hashing import Tokenizer, compute_chained_block_hashes
from llmd_lite.protocol.types import (
    HEADER_SESSION_ID,
    ExtProcRequestArrival,
    KVEvent,
    KVEventType,
    PodMetrics,
    PodSnapshot,
    PodSpec,
    StorageTier,
)
from llmd_lite.workers.base import format_prometheus_metrics


def test_chained_block_hashes_causal_and_partial_block_exclusion() -> None:
    tok = Tokenizer()
    base = "alpha beta gamma delta " * 10
    t1 = tok.encode(base)
    h1 = compute_chained_block_hashes(t1, block_size=16)
    assert len(h1) == len(t1) // 16
    assert len(h1) >= 2

    # Appending tokens preserves earlier prefix hashes
    t2 = tok.encode(base + "extra suffix tokens here")
    h2 = compute_chained_block_hashes(t2, block_size=16)
    assert h2[: len(h1)] == h1

    # Changing the first token invalidates EVERY downstream chained block hash
    t3 = tok.encode("ZETA " + base)
    h3 = compute_chained_block_hashes(t3, block_size=16)
    assert all(a != b for a, b in zip(h1, h3, strict=False))


def test_prometheus_format_and_parse_roundtrip() -> None:
    spec = PodSpec(pod_id="w-0", url="http://127.0.0.1:8001")
    metrics = PodMetrics(
        num_requests_running=3,
        num_requests_waiting=2,
        gpu_cache_usage_perc=0.625,
        cpu_cache_usage_perc=0.125,
        prefix_cache_hit_rate=0.75,
        active_tokens=2048,
        avg_ttft_ms=42.5,
        avg_tpot_ms=11.2,
        p90_ttft_ms=80.0,
        p90_tpot_ms=16.5,
        total_completed=19,
    )
    text = format_prometheus_metrics(spec, metrics)
    parsed = parse_prometheus_metrics(text)
    assert parsed.num_requests_running == 3
    assert parsed.num_requests_waiting == 2
    assert parsed.gpu_cache_usage_perc == pytest.approx(0.625, abs=1e-4)
    assert parsed.active_tokens == 2048
    assert parsed.p90_ttft_ms == pytest.approx(80.0, abs=1e-2)
    assert parsed.total_completed == 19


def test_scorers_and_pickers_composition() -> None:
    kv = PreciseKVIndexer(enable_zmq=False)
    prompt = "System instructions for agentic coding workflow. " * 10
    hashes = kv.get_block_hashes(prompt)
    kv.apply_event(
        KVEvent(
            event_type=KVEventType.BLOCK_STORED,
            pod_id="pod-a",
            block_hashes=hashes,
            tier=StorageTier.GPU,
        )
    )

    pods = [
        PodSnapshot(
            spec=PodSpec(pod_id="pod-a", url="http://a"),
            metrics=PodMetrics(num_requests_running=0, gpu_cache_usage_perc=0.2, active_tokens=100),
        ),
        PodSnapshot(
            spec=PodSpec(pod_id="pod-b", url="http://b"),
            metrics=PodMetrics(num_requests_running=6, gpu_cache_usage_perc=0.9, active_tokens=6000),
        ),
    ]
    sess = SessionAffinityScorer()
    sess.record_session("sess-42", "pod-a")
    lru = NoHitLRUScorer()
    lru.record_used("pod-b")

    pipe = SchedulerPipeline(
        filters=[HealthyPodFilter()],
        scorers=[
            WeightedScorer(PrefixCacheScorer(kv), weight=2.0),
            WeightedScorer(QueueDepthScorer(), weight=1.5),
            WeightedScorer(KVUtilScorer(), weight=1.0),
            WeightedScorer(TokenLoadScorer(), weight=1.0),
            WeightedScorer(sess, weight=1.0),
            WeightedScorer(lru, weight=0.5),
        ],
        picker=MaxScorePicker(),
    )
    res = pipe.schedule(pods, ExtProcRequestArrival(prompt=prompt, session_id="sess-42"))
    assert res is not None
    assert res.pod.pod_id == "pod-a"
    assert res.total_scores["pod-a"] > res.total_scores["pod-b"]

    # WeightedRandomPicker picks from valid candidates reproducibly with seed
    wr = WeightedRandomPicker(temperature=0.2, seed=123)
    picks = {wr.pick({"pod-a": 0.9, "pod-b": 0.85}) for _ in range(30)}
    assert picks == {"pod-a", "pod-b"}


@pytest.mark.asyncio
async def test_decoupled_proxy_epp_worker_json_and_sse_streaming() -> None:
    cluster = await start_sim_cluster(
        worker_configs=[
            {"pod_id": "worker-0", "gpu_profile": "h100_sxm"},
            {"pod_id": "worker-1", "gpu_profile": "h100_sxm"},
        ],
        time_scale=0.005,
    )
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            # 1. Non-streaming /v1/completions + session affinity
            r1 = await client.post(
                f"{cluster.proxy_url}/v1/completions",
                json={"prompt": "Hello distributed inference world " * 8, "max_tokens": 6},
                headers={HEADER_SESSION_ID: "sticky-1"},
            )
            assert r1.status_code == 200
            body1 = r1.json()
            assert body1["object"] == "text_completion"
            assert body1["usage"]["completion_tokens"] == 6
            chosen1 = r1.headers["x-llmd-selected-pod"]

            # Follow-up in same session sticks to chosen1
            r2 = await client.post(
                f"{cluster.proxy_url}/v1/completions",
                json={"prompt": "Hello distributed inference world " * 8 + "turn 2", "max_tokens": 4},
                headers={HEADER_SESSION_ID: "sticky-1"},
            )
            assert r2.status_code == 200
            assert r2.headers["x-llmd-selected-pod"] == chosen1

            # 2. Real SSE streaming on /v1/chat/completions
            chunks: list[str] = []
            async with client.stream(
                "POST",
                f"{cluster.proxy_url}/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "Stream tokens please"}],
                    "max_tokens": 5,
                    "stream": True,
                },
            ) as stream_resp:
                assert stream_resp.status_code == 200
                async for line in stream_resp.aiter_lines():
                    if line.startswith("data: "):
                        chunks.append(line)

            assert chunks[-1] == "data: [DONE]"
            assert len(chunks) == 6  # 5 token chunks + [DONE]
            # Verify ext-proc response completion released all in-flight slots
            assert cluster.epp.flow_controller.in_flight_count == 0
    finally:
        await cluster.stop()
