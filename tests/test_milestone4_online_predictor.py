"""Online latency predictor: stratified buffer, exact GBDT, hetero routing, fallback, off-loop training."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

from llmd_lite.epp.scorers import (
    HealthyPodFilter,
    LatencyScorer,
    MaxScorePicker,
    SchedulerPipeline,
    WeightedScorer,
)
from llmd_lite.predictor.online_predictor import (
    LatencyFeatures,
    NumpyGBDT,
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
from llmd_lite.workers.gpu_profiles import decode_step_ms, get_gpu_profile, prefill_ms


def _truth(gpu: GpuProfileName, n: int, running: int) -> tuple[float, float]:
    hw = get_gpu_profile(gpu)
    m = hw.default_model
    ttft = prefill_ms(hw, m, uncached_tokens=n) + running * decode_step_ms(hw, m, batch_size=running + 1, avg_ctx=n)
    return ttft, decode_step_ms(hw, m, batch_size=running + 1, avg_ctx=n)


def test_stratified_replay_buffer_preserves_rare_buckets() -> None:
    buf = StratifiedReplayBuffer(max_per_bucket=5)
    for _ in range(50):
        buf.add(LatencyFeatures(prompt_tokens=32, uncached_prompt_tokens=32), 10.0, 5.0)
    for _ in range(2):
        buf.add(
            LatencyFeatures(prompt_tokens=3000, uncached_prompt_tokens=3000, running_reqs=8, gpu_profile=GpuProfileName.L40S),
            900.0,
            45.0,
        )
    counts = buf.bucket_counts()
    assert counts["h100_sxm/short/idle"] == 5
    assert counts["l40s/xlarge/heavy"] == 2


def test_numpy_gbdt_finds_exact_split() -> None:
    x = np.arange(40, dtype=float).reshape(-1, 1)
    y = np.where(x[:, 0] > 22.5, 100.0, 1.0)
    model = NumpyGBDT(n_estimators=8, max_depth=1, learning_rate=1.0).fit(x, y)
    assert model.predict_one(np.array([22.0])) == pytest.approx(1.0)
    assert model.predict_one(np.array([23.0])) == pytest.approx(100.0)


def test_online_predictor_learns_hetero_hardware_and_falls_back() -> None:
    pred = OnlineLatencyPredictor(min_train_samples=16, retrain_every=12, background_training=False)
    assert pred.predict(LatencyFeatures(prompt_tokens=1024, uncached_prompt_tokens=1024)).source == "heuristic_fallback"
    rng = np.random.default_rng(19)
    for _ in range(150):
        gpu = GpuProfileName.H100_SXM if rng.random() < 0.5 else GpuProfileName.L40S
        n = int(rng.choice([64, 256, 1024, 2048]))
        run = int(rng.integers(0, 4))
        ttft, tpot = _truth(gpu, n, run)
        pred.observe(LatencyFeatures(prompt_tokens=n, uncached_prompt_tokens=n, running_reqs=run, gpu_profile=gpu), ttft, tpot)
    assert pred.model_version >= 1
    pods = [
        PodSnapshot(spec=PodSpec(pod_id="h100", url="http://h", gpu_profile=GpuProfileName.H100_SXM), metrics=PodMetrics(num_requests_running=1)),
        PodSnapshot(spec=PodSpec(pod_id="l40s", url="http://l", gpu_profile=GpuProfileName.L40S), metrics=PodMetrics()),
    ]
    pipe = SchedulerPipeline(filters=[HealthyPodFilter()], scorers=[WeightedScorer(LatencyScorer(pred))], picker=MaxScorePicker())
    res = pipe.schedule(pods, ExtProcRequestArrival(prompt="heavy context " * 600, max_tokens=64))
    assert res is not None and res.pod.pod_id == "h100"
    pred.unavailable = True
    assert pred.predict(LatencyFeatures(prompt_tokens=512, uncached_prompt_tokens=512)).source == "heuristic_fallback"


@pytest.mark.asyncio
async def test_retraining_runs_off_the_event_loop() -> None:
    pred = OnlineLatencyPredictor(min_train_samples=16, retrain_every=4, max_per_bucket=4000)
    rng = np.random.default_rng(3)
    feats = [
        LatencyFeatures(prompt_tokens=int(n), uncached_prompt_tokens=int(n), running_reqs=int(r))
        for n, r in zip(rng.integers(16, 4096, 3000), rng.integers(0, 16, 3000), strict=True)
    ]
    for f in feats[:-1]:
        pred.buffer.add(f, float(f.prompt_tokens) / 10, 7.0)
    t0 = time.perf_counter()
    pred.observe(feats[-1], 1.0, 7.0)  # triggers the first (large) fit
    observe_ms = (time.perf_counter() - t0) * 1000
    assert pred.training_in_progress
    ticks = 0
    while pred.training_in_progress:
        ticks += 1
        await asyncio.sleep(0.001)
    await pred.wait_idle()
    assert observe_ms < 50 and ticks > 1  # loop kept running while the fit happened
    assert pred.model_version == 1
    assert pred.predict(feats[0]).source in ("gbdt", "xgboost")
