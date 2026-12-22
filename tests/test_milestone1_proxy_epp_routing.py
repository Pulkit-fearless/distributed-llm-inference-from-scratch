"""Protocol hashing, prompt processing, data layer, scorers/pickers, and Proxy <-> EPP over HTTP/SSE."""

from __future__ import annotations

import httpx
import pytest

from llmd_lite.cluster import start_sim_cluster
from llmd_lite.epp.data_layer import parse_prometheus_metrics
from llmd_lite.epp.kv_index import PreciseKVIndexer
from llmd_lite.epp.scorers import (
    HealthyPodFilter,
    KVUtilScorer,
    LatencyScorer,
    MaxScorePicker,
    NoHitLRUScorer,
    PrefixCacheScorer,
    QueueDepthScorer,
    SchedulerPipeline,
    SchedulingContext,
    SessionAffinityScorer,
    WeightedRandomPicker,
    WeightedScorer,
)
from llmd_lite.epp.server import EndpointPicker
from llmd_lite.predictor.online_predictor import LatencyPrediction, OnlineLatencyPredictor
from llmd_lite.protocol.hashing import Tokenizer, compute_chained_block_hashes, kv_namespace
from llmd_lite.protocol.prompt import PromptProcessor
from llmd_lite.protocol.types import (
    HEADER_SESSION_ID,
    ChatMessage,
    ExtProcRequestArrival,
    KVEvent,
    KVEventType,
    PodMetrics,
    PodSnapshot,
    PodSpec,
    StorageTier,
)
from llmd_lite.workers.base import format_prometheus_metrics

QWEN = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


def _hf_tokenizer():  # local HF cache only; never downloads in tests
    try:
        import os

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(QWEN)
    except Exception:
        return None


def test_chained_block_hashes_causal_and_partial_block_exclusion() -> None:
    tok = Tokenizer()
    base = "alpha beta gamma delta " * 10
    t1 = tok.encode(base)
    h1 = compute_chained_block_hashes(t1, block_size=16)
    assert len(h1) == len(t1) // 16 >= 2
    h2 = compute_chained_block_hashes(tok.encode(base + "extra suffix tokens here"), block_size=16)
    assert h2[: len(h1)] == h1
    h3 = compute_chained_block_hashes(tok.encode("ZETA " + base), block_size=16)
    assert all(a != b for a, b in zip(h1, h3, strict=False))


def test_block_hashes_are_seeded_by_model_revision() -> None:
    ids = Tokenizer().encode("same prompt tokens " * 20)
    v1 = compute_chained_block_hashes(ids, namespace=kv_namespace("m", "v1"))
    v2 = compute_chained_block_hashes(ids, namespace=kv_namespace("m", "v2"))
    lora = compute_chained_block_hashes(ids, namespace=kv_namespace("m", "v1", "adapter-a"))
    assert v1 and not set(v1) & set(v2) and not set(v1) & set(lora)


def test_epp_and_worker_tokenize_identically_with_real_chat_template() -> None:
    tok = _hf_tokenizer()
    if tok is None:
        pytest.skip("Qwen tokenizer not in the local HF cache")
    epp_side = PromptProcessor(tok)
    worker_side = PromptProcessor(tok)
    messages = [ChatMessage(role="system", content="Be brief."), ChatMessage(role="user", content="hi")]
    rendered = epp_side.render_chat(messages)
    assert rendered.startswith("<|im_start|>system\nBe brief.<|im_end|>")
    assert rendered.endswith("<|im_start|>assistant\n")
    a = epp_side.prepare(messages=messages)
    b = worker_side.prepare(prompt=worker_side.render_chat(messages))
    assert a.token_ids == b.token_ids
    ns = kv_namespace(QWEN, "v1")
    assert a.block_hashes(ns) == b.block_hashes(ns)


def test_prometheus_format_and_parse_roundtrip() -> None:
    spec = PodSpec(pod_id="w-0", url="http://127.0.0.1:8001")
    metrics = PodMetrics(
        num_requests_running=3,
        num_requests_waiting=2,
        gpu_cache_usage_perc=0.625,
        active_tokens=2048,
        kv_events_seq=41,
        p90_ttft_ms=80.0,
        total_completed=19,
    )
    parsed = parse_prometheus_metrics(format_prometheus_metrics(spec, metrics))
    assert parsed.num_requests_running == 3
    assert parsed.num_requests_waiting == 2
    assert parsed.gpu_cache_usage_perc == pytest.approx(0.625, abs=1e-4)
    assert parsed.active_tokens == 2048
    assert parsed.kv_events_seq == 41
    assert parsed.total_completed == 19


def test_scorers_and_pickers_composition() -> None:
    kv = PreciseKVIndexer(enable_zmq=False)
    prompt = "System instructions for agentic coding workflow. " * 10
    pod_a = PodSnapshot(
        spec=PodSpec(pod_id="pod-a", url="http://a"),
        metrics=PodMetrics(num_requests_running=0, gpu_cache_usage_perc=0.2, active_tokens=100),
    )
    pod_b = PodSnapshot(
        spec=PodSpec(pod_id="pod-b", url="http://b"),
        metrics=PodMetrics(num_requests_running=6, gpu_cache_usage_perc=0.9, active_tokens=6000),
    )
    prepared = PromptProcessor().prepare(prompt=prompt)
    kv.apply_event(
        KVEvent(
            event_type=KVEventType.BLOCK_STORED,
            pod_id="pod-a",
            block_hashes=prepared.block_hashes(pod_a.kv_namespace),
            tier=StorageTier.GPU,
        )
    )
    sess = SessionAffinityScorer()
    sess.record_session("sess-42", "pod-a")
    lru = NoHitLRUScorer(kv)
    lru.record_used("pod-b")
    pipe = SchedulerPipeline(
        filters=[HealthyPodFilter()],
        scorers=[
            WeightedScorer(PrefixCacheScorer(kv), weight=2.0),
            WeightedScorer(QueueDepthScorer(), weight=1.5),
            WeightedScorer(KVUtilScorer(), weight=1.0),
            WeightedScorer(sess, weight=1.0),
            WeightedScorer(lru, weight=0.5),
        ],
        picker=MaxScorePicker(seed=0),
    )
    res = pipe.schedule([pod_a, pod_b], ExtProcRequestArrival(prompt=prompt, session_id="sess-42"))
    assert res is not None and res.pod.pod_id == "pod-a"
    assert res.total_scores["pod-a"] > res.total_scores["pod-b"]

    wr = WeightedRandomPicker(temperature=0.2, seed=123)
    assert {wr.pick({"pod-a": 0.9, "pod-b": 0.85}) for _ in range(30)} == {"pod-a", "pod-b"}
    # Exact ties are broken randomly rather than always favouring the first pod.
    mp = MaxScorePicker(seed=1)
    assert {mp.pick({"a": 0.5, "b": 0.5, "c": 0.1}) for _ in range(30)} == {"a", "b"}


class _FixedPredictor(OnlineLatencyPredictor):
    def __init__(self, ttft: dict[str, float]) -> None:
        super().__init__()
        self._ttft = ttft

    def predict(self, features):  # type: ignore[override]
        return LatencyPrediction(ttft_ms=self._ttft[features.gpu_profile.value], tpot_ms=10.0, source="fixed")


def test_latency_scorer_is_in_slo_units_not_min_max() -> None:
    """A 0.1 ms predicted difference must not become a full 0 -> 1 score swing."""
    pods = [
        PodSnapshot(spec=PodSpec(pod_id="a", url="http://a", gpu_profile="h100_sxm")),
        PodSnapshot(spec=PodSpec(pod_id="b", url="http://b", gpu_profile="l40s")),
    ]
    scorer = LatencyScorer(_FixedPredictor({"h100_sxm": 100.0, "l40s": 100.1}))
    ctx = SchedulingContext.build(ExtProcRequestArrival(prompt="x", target_slo_ttft_ms=200, target_slo_tpot_ms=50))
    scores = scorer.score(pods, ctx)
    assert abs(scores["a"] - scores["b"]) < 1e-3
    scorer = LatencyScorer(_FixedPredictor({"h100_sxm": 100.0, "l40s": 400.0}))
    scores = scorer.score(pods, SchedulingContext.build(ctx.request))
    assert scores["a"] > scores["b"] + 0.15


@pytest.mark.asyncio
async def test_epp_prepares_prompt_once_per_request() -> None:
    proc = PromptProcessor()
    epp = EndpointPicker(kv_index=PreciseKVIndexer(enable_zmq=False), prompt_processor=proc)
    for i in range(3):
        epp.register_pod(PodSpec(pod_id=f"p{i}", url=f"http://p{i}"), local_engine=_StaticMetrics(), oracle=True)
    seen = []
    orig = proc.prepare

    def spy(**kw):
        p = orig(**kw)
        seen.append(p)
        return p

    proc.prepare = spy  # type: ignore[method-assign]
    dec = await epp.on_request_arrival(ExtProcRequestArrival(prompt="shared system prompt " * 40))
    assert dec.selected_pod_id is not None
    assert proc.encode_calls == 1
    assert len(seen) == 1 and seen[0].hash_computations == 1  # all pods share one namespace


class _StaticMetrics:
    def get_metrics(self) -> PodMetrics:
        return PodMetrics()


@pytest.mark.asyncio
async def test_decoupled_proxy_epp_worker_json_and_sse_streaming() -> None:
    cluster = await start_sim_cluster(
        worker_configs=[{"pod_id": "worker-0"}, {"pod_id": "worker-1"}],
        time_scale=0.005,
    )
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r1 = await client.post(
                f"{cluster.proxy_url}/v1/completions",
                json={"prompt": "Hello distributed inference world " * 8, "max_tokens": 6},
                headers={HEADER_SESSION_ID: "sticky-1"},
            )
            assert r1.status_code == 200
            body1 = r1.json()
            assert body1["object"] == "text_completion"
            assert body1["usage"]["completion_tokens"] == 6
            assert body1["llmd_timing"]["e2e_ttft_ms"] >= body1["llmd_timing"]["dispatch_ttft_ms"] > 0
            chosen1 = r1.headers["x-llmd-selected-pod"]

            r2 = await client.post(
                f"{cluster.proxy_url}/v1/completions",
                json={"prompt": "Hello distributed inference world " * 8 + "turn 2", "max_tokens": 4},
                headers={HEADER_SESSION_ID: "sticky-1"},
            )
            assert r2.status_code == 200
            assert r2.headers["x-llmd-selected-pod"] == chosen1

            chunks: list[str] = []
            async with client.stream(
                "POST",
                f"{cluster.proxy_url}/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "Stream tokens please"}], "max_tokens": 5, "stream": True},
            ) as stream_resp:
                assert stream_resp.status_code == 200
                async for line in stream_resp.aiter_lines():
                    if line.startswith("data: "):
                        chunks.append(line)
            assert chunks[-1] == "data: [DONE]"
            assert len(chunks) == 6
            assert cluster.epp.flow_controller.in_flight_count == 0
    finally:
        await cluster.stop()
