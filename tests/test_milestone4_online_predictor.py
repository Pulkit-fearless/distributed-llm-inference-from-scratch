"""Milestone 4 tests: Online Latency Predictor, Stratified Bucketing, Hetero GPU & Fallback."""

from __future__ import annotations

import numpy as np

from llmd_lite.epp.scorers import (
    HealthyPodFilter,
    LatencyScorer,
    MaxScorePicker,
    SchedulerPipeline,
    WeightedScorer,
)
from llmd_lite.predictor.online_predictor import (
    LatencyFeatures,
    OnlineLatencyPredictor,
    StratifiedReplayBuffer,
)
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


def test_stratified_replay_buffer_preserves_rare_buckets() -> None:
    buf = StratifiedReplayBuffer(max_per_bucket=5)
    # Flood 50 short idle H100 samples
    for _ in range(50):
        buf.add(
            LatencyFeatures(
                prompt_tokens=32,
                uncached_prompt_tokens=32,
                running_reqs=0,
                gpu_profile=GpuProfileName.H100_SXM,
            ),
            10.0,
            5.0,
        )
    # Add 2 rare xlarge heavy L40S samples
    for _ in range(2):
        buf.add(
            LatencyFeatures(
                prompt_tokens=3000,
                uncached_prompt_tokens=3000,
                running_reqs=8,
                gpu_profile=GpuProfileName.L40S,
            ),
            900.0,
            45.0,
        )
    counts = buf.bucket_counts()
    assert counts["h100_sxm/short/idle"] == 5  # Bounded!
    assert counts["l40s/xlarge/heavy"] == 2  # Preserved!


def test_online_predictor_trains_avoids_hetero_trap_and_falls_back() -> None:
    pred = OnlineLatencyPredictor(min_train_samples=16, retrain_every=12)

    # 1. Cold start uses heuristic fallback
    cold = pred.predict(
        LatencyFeatures(
            prompt_tokens=1024,
            uncached_prompt_tokens=1024,
            gpu_profile=GpuProfileName.H100_SXM,
        )
    )
    assert cold.source == "heuristic_fallback"

    # 2. Online training across H100 and L40S
    rng = np.random.default_rng(19)
    for _ in range(100):
        gpu = GpuProfileName.H100_SXM if rng.random() < 0.5 else GpuProfileName.L40S
        prof = get_gpu_profile(gpu)
        n = int(rng.choice([64, 256, 1024, 2048]))
        run = int(rng.integers(0, 4))
        ttft = compute_prefill_ms(prof, uncached_tokens=n, concurrent_prefills=run + 1)
        tpot = compute_decode_tpot_ms(prof, active_batch_size=run + 1, active_kv_tokens=n)
        pred.observe(
            LatencyFeatures(
                prompt_tokens=n,
                uncached_prompt_tokens=n,
                running_reqs=run,
                active_tokens=n,
                gpu_profile=gpu,
            ),
            ttft,
            tpot,
        )

    assert pred.model_version >= 1

    # 3. LatencyScorer picks busy H100 (1 running) over idle L40S for heavy prompt
    pods = [
        PodSnapshot(
            spec=PodSpec(pod_id="h100-0", url="http://h100", gpu_profile=GpuProfileName.H100_SXM),
            metrics=PodMetrics(num_requests_running=1, active_tokens=256),
        ),
        PodSnapshot(
            spec=PodSpec(pod_id="l40s-0", url="http://l40s", gpu_profile=GpuProfileName.L40S),
            metrics=PodMetrics(num_requests_running=0, active_tokens=0),
        ),
    ]
    pipe = SchedulerPipeline(
        filters=[HealthyPodFilter()],
        scorers=[WeightedScorer(LatencyScorer(pred), weight=1.0)],
        picker=MaxScorePicker(),
    )
    res = pipe.schedule(pods, ExtProcRequestArrival(prompt="heavy context " * 600, max_tokens=64))
    assert res is not None
    assert res.pod.pod_id == "h100-0"
    assert res.context.predictions["h100-0"].ttft_ms < res.context.predictions["l40s-0"].ttft_ms

    # 4. Fault fallback when predictor is unavailable
    pred.unavailable = True
    fb = pred.predict(
        LatencyFeatures(
            prompt_tokens=512,
            uncached_prompt_tokens=512,
            gpu_profile=GpuProfileName.L40S,
        )
    )
    assert fb.source == "heuristic_fallback"
