"""Experiment 04 (Milestone 4): Online Latency Predictor & Avoiding the Heterogeneous GPU Trap.

Thesis:
In a heterogeneous GPU pool (e.g., 2x H100 SXM + 2x L40S):
- **The Heterogeneous GPU Trap**: A naive `QueueDepthScorer` sees H100 has 1 running request
  and L40S has 0 running requests, so it dispatches a heavy 2,000-token prompt to the 3.2x
  slower L40S — causing massive TTFT/TPOT tail spikes!
- **Online Latency Predictor**: Learns hardware-specific TTFT & TPOT online from streamed
  response latencies using stratified bucketing across `(gpu_profile, prompt_len, load)`
  and automatically falls back to a safe heuristic whenever unavailable.
"""

from __future__ import annotations

import asyncio

import numpy as np

from llmd_lite.epp.scorers import (
    HealthyPodFilter,
    LatencyScorer,
    MaxScorePicker,
    QueueDepthScorer,
    SchedulerPipeline,
    WeightedScorer,
)
from llmd_lite.predictor.online_predictor import LatencyFeatures, OnlineLatencyPredictor
from llmd_lite.protocol.types import (
    ExtProcRequestArrival,
    GpuProfileName,
    PodMetrics,
    PodSnapshot,
    PodSpec,
)
from llmd_lite.workers.gpu_profiles import (
    compute_decode_tpot_ms,
    compute_prefill_ms,
    get_gpu_profile,
)


def simulate_true_latency(pod: PodSnapshot, prompt_tokens: int) -> tuple[float, float]:
    prof = get_gpu_profile(pod.spec.gpu_profile)
    ttft = compute_prefill_ms(
        prof,
        uncached_tokens=prompt_tokens,
        tp_size=pod.spec.tp_size,
        concurrent_prefills=pod.metrics.num_requests_running + 1,
        active_decode_reqs=pod.metrics.num_requests_running,
    )
    tpot = compute_decode_tpot_ms(
        prof,
        active_batch_size=pod.metrics.num_requests_running + 1,
        active_kv_tokens=pod.metrics.active_tokens + prompt_tokens,
        tp_size=pod.spec.tp_size,
    )
    return ttft, tpot


async def main() -> None:
    print("=== Experiment 04: Online Latency Predictor & Heterogeneous GPU Trap (H100 vs L40S) ===")

    predictor = OnlineLatencyPredictor(min_train_samples=16, retrain_every=12)

    # Verify cold heuristic fallback before training
    probe_feat = LatencyFeatures(
        prompt_tokens=1500,
        uncached_prompt_tokens=1500,
        running_reqs=1,
        gpu_profile=GpuProfileName.H100_SXM,
    )
    cold_pred = predictor.predict(probe_feat)
    assert cold_pred.source == "heuristic_fallback"

    # Stream realistic online training observations across H100 and L40S & prompt lengths
    rng = np.random.default_rng(7)
    for _ in range(120):
        gpu = GpuProfileName.H100_SXM if rng.random() < 0.5 else GpuProfileName.L40S
        prompt_toks = int(rng.choice([64, 256, 768, 1600, 2400]))
        running = int(rng.integers(0, 5))
        waiting = int(rng.integers(0, 3))
        active = running * 400
        snap = PodSnapshot(
            spec=PodSpec(pod_id="tmp", url="http://local", gpu_profile=gpu),
            metrics=PodMetrics(
                num_requests_running=running,
                num_requests_waiting=waiting,
                active_tokens=active,
            ),
        )
        true_ttft, true_tpot = simulate_true_latency(snap, prompt_toks)
        feats = LatencyFeatures(
            prompt_tokens=prompt_toks,
            uncached_prompt_tokens=prompt_toks,
            running_reqs=running,
            waiting_reqs=waiting,
            active_tokens=active,
            gpu_profile=gpu,
        )
        predictor.observe(feats, true_ttft, true_tpot)

    stats = predictor.stats()
    print(
        f"  Trained online : backend={stats['backend']}, version={stats['model_version']}, "
        f"buckets={len(stats['buckets'])}, rolling_ttft_mae={stats['rolling_ttft_mae_ms']}ms"
    )
    assert stats["model_version"] >= 1
    assert len(stats["buckets"]) >= 4

    # Heterogeneous cluster snapshot: H100 has 1 running req, L40S is idle (0 running)!
    pods = [
        PodSnapshot(
            spec=PodSpec(pod_id="h100-0", url="http://h100-0", gpu_profile=GpuProfileName.H100_SXM),
            metrics=PodMetrics(num_requests_running=1, active_tokens=512),
        ),
        PodSnapshot(
            spec=PodSpec(pod_id="l40s-0", url="http://l40s-0", gpu_profile=GpuProfileName.L40S),
            metrics=PodMetrics(num_requests_running=0, active_tokens=0),
        ),
    ]

    naive_pipe = SchedulerPipeline(
        filters=[HealthyPodFilter()],
        scorers=[WeightedScorer(QueueDepthScorer(), weight=1.0)],
        picker=MaxScorePicker(),
    )
    smart_pipe = SchedulerPipeline(
        filters=[HealthyPodFilter()],
        scorers=[WeightedScorer(LatencyScorer(predictor), weight=1.0)],
        picker=MaxScorePicker(),
    )

    # Evaluate 20 heavy prompts (approx 1,600 tokens)
    heavy_prompt = "Summarize distributed attention mechanics and tensor parallelism. " * 140
    req = ExtProcRequestArrival(prompt=heavy_prompt, max_tokens=64)

    naive_res = naive_pipe.schedule(pods, req)
    smart_res = smart_pipe.schedule(pods, req)
    assert naive_res is not None and smart_res is not None

    naive_ttft, naive_tpot = simulate_true_latency(naive_res.pod, naive_res.context.prompt_tokens)
    smart_ttft, smart_tpot = simulate_true_latency(smart_res.pod, smart_res.context.prompt_tokens)

    print(
        f"  Naive QueueDepth : picked {naive_res.pod.pod_id:6s} -> true TTFT={naive_ttft:6.1f}ms, TPOT={naive_tpot:5.1f}ms"
    )
    print(
        f"  LatencyPredictor : picked {smart_res.pod.pod_id:6s} -> true TTFT={smart_ttft:6.1f}ms, TPOT={smart_tpot:5.1f}ms"
    )
    assert naive_res.pod.pod_id == "l40s-0", "Naive queue-depth falls into the heterogeneous GPU trap"
    assert smart_res.pod.pod_id == "h100-0", "Online predictor should avoid L40S for heavy prompt"
    assert smart_ttft < naive_ttft

    # Verify automatic heuristic fallback when predictor becomes unavailable
    predictor.unavailable = True
    fallback_pred = predictor.predict(probe_feat)
    print(
        f"  Fault Fallback   : unavailable=True -> source={fallback_pred.source}, "
        f"ttft={fallback_pred.ttft_ms}ms (routing never stalls)"
    )
    assert fallback_pred.source == "heuristic_fallback"
    print("PASS: Online latency predictor avoids the heterogeneous GPU trap and falls back cleanly.")


if __name__ == "__main__":
    asyncio.run(main())
