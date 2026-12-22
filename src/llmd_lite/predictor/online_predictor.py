"""Online latency predictor (TTFT & TPOT) with stratified replay buffer and fallback.

Upstream llm-d has a comparable (non-default) `latency-scorer` backed by an online-trained
predictor (with XGBoost support). Training here never runs on the EPP event loop: `observe()`
only appends to the buffer; when a refit is due, the fit runs in a worker thread
(`asyncio.to_thread`) on a snapshot of the buffer and the new (ttft, tpot) model pair is
swapped in with a single reference assignment, so `predict()` always sees a consistent pair.

First principles:
Queue depth alone lies in heterogeneous clusters (e.g., H100 + L40S) and under variable
prompt lengths:
- 1 waiting 2,048-token prompt on an L40S can take 5x longer than 3 waiting 64-token prompts
  on an H100.
- To route by actual predicted TTFT & TPOT against request SLOs, we train lightweight
  gradient-boosted regression trees online from streamed response latencies.
- Stratified bucketing prevents common short/idle traffic from evicting rare long/heavy
  observations out of the training window.
- When cold, unhealthy, or unavailable, the predictor degrades gracefully to an analytical
  heuristic fallback so the critical routing path never blocks.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

from llmd_lite.protocol.types import GpuProfileName

try:  # Optional XGBoost accelerator (`uv sync --extra xgboost`)
    import xgboost as xgb

    XGBOOST_AVAILABLE = True
except ImportError:
    xgb = None
    XGBOOST_AVAILABLE = False


GPU_PROFILE_INDEX: dict[GpuProfileName, float] = {
    GpuProfileName.H100_SXM: 0.0,
    GpuProfileName.A100_80G: 1.0,
    GpuProfileName.L40S: 2.0,
    GpuProfileName.M4_PRO: 3.0,
}


class LatencyFeatures(BaseModel):
    prompt_tokens: int
    uncached_prompt_tokens: int
    prefix_hit_ratio: float = 0.0
    max_tokens: int = 64
    running_reqs: int = 0
    waiting_reqs: int = 0
    gpu_kv_util: float = 0.0
    active_tokens: int = 0
    gpu_profile: GpuProfileName = GpuProfileName.H100_SXM
    tp_size: int = 1

    def to_vector(self) -> np.ndarray:
        prof_idx = GPU_PROFILE_INDEX.get(self.gpu_profile, 0.0)
        uncached_sq = (self.uncached_prompt_tokens * self.prompt_tokens) / 1e6
        return np.array(
            [
                float(self.prompt_tokens),
                float(self.uncached_prompt_tokens),
                float(uncached_sq),
                float(self.prefix_hit_ratio),
                float(self.max_tokens),
                float(self.running_reqs),
                float(self.waiting_reqs),
                float(self.gpu_kv_util),
                float(self.active_tokens),
                float(prof_idx),
                float(self.tp_size),
            ],
            dtype=np.float64,
        )


class LatencyPrediction(BaseModel):
    ttft_ms: float
    tpot_ms: float
    source: str  # "xgboost" | "gbdt" | "heuristic_fallback"
    model_version: int = 0


@dataclass
class _TreeNode:
    feature_idx: int | None = None
    threshold: float = 0.0
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    value: float = 0.0


class NumpyGBDT:
    """Fast, pure-NumPy Gradient Boosted Regression Trees (zero C/OpenMP dependencies)."""

    def __init__(
        self,
        *,
        n_estimators: int = 24,
        max_depth: int = 3,
        learning_rate: float = 0.18,
        min_samples_leaf: int = 2,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_samples_leaf = min_samples_leaf
        self._init_pred: float = 0.0
        self._trees: list[_TreeNode] = []

    def _best_split(self, X: np.ndarray, y: np.ndarray) -> tuple[int | None, float]:
        """Exact best squared-error split via sorted prefix sums: O(n log n) per feature."""
        n = len(y)
        msl = self.min_samples_leaf
        best_loss, best_feat, best_thresh = float("inf"), None, 0.0
        tot, tot2 = float(y.sum()), float((y * y).sum())
        left_n = np.arange(1, n, dtype=np.float64)
        right_n = n - left_n
        for f in range(X.shape[1]):
            order = np.argsort(X[:, f], kind="stable")
            xs, ys = X[order, f], y[order]
            cs, cs2 = np.cumsum(ys)[:-1], np.cumsum(ys * ys)[:-1]
            sse = (cs2 - cs * cs / left_n) + ((tot2 - cs2) - (tot - cs) ** 2 / right_n)
            valid = xs[:-1] < xs[1:]
            valid[: msl - 1] = False
            if msl > 1:
                valid[n - msl :] = False
            if not valid.any():
                continue
            sse = np.where(valid, sse, np.inf)
            i = int(np.argmin(sse))
            if sse[i] < best_loss:
                best_loss, best_feat, best_thresh = float(sse[i]), f, float((xs[i] + xs[i + 1]) / 2)
        return best_feat, best_thresh

    def _fit_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or float(np.var(y)) < 1e-8:
            return _TreeNode(value=float(np.mean(y)))
        feat, thresh = self._best_split(X, y)
        if feat is None:
            return _TreeNode(value=float(np.mean(y)))
        left_mask = X[:, feat] <= thresh
        return _TreeNode(
            feature_idx=feat,
            threshold=thresh,
            left=self._fit_tree(X[left_mask], y[left_mask], depth + 1),
            right=self._fit_tree(X[~left_mask], y[~left_mask], depth + 1),
        )

    @staticmethod
    def _predict_node(node: _TreeNode, x: np.ndarray) -> float:
        cur = node
        while cur.feature_idx is not None:
            nxt = cur.left if x[cur.feature_idx] <= cur.threshold else cur.right
            assert nxt is not None
            cur = nxt
        return cur.value

    @classmethod
    def _predict_many(cls, node: _TreeNode, X: np.ndarray) -> np.ndarray:
        if node.feature_idx is None:
            return np.full(len(X), node.value)
        assert node.left is not None and node.right is not None
        out = np.empty(len(X))
        mask = X[:, node.feature_idx] <= node.threshold
        out[mask] = cls._predict_many(node.left, X[mask])
        out[~mask] = cls._predict_many(node.right, X[~mask])
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> NumpyGBDT:
        self._init_pred = float(np.mean(y))
        self._trees = []
        preds = np.full(len(y), self._init_pred, dtype=np.float64)
        for _ in range(self.n_estimators):
            residuals = y - preds
            if float(np.std(residuals)) < 1e-6:
                break
            tree = self._fit_tree(X, residuals, 0)
            self._trees.append(tree)
            preds += self.learning_rate * self._predict_many(tree, X)
        return self

    def predict_one(self, x: np.ndarray) -> float:
        val = self._init_pred
        for tree in self._trees:
            val += self.learning_rate * self._predict_node(tree, x)
        return float(val)


class StratifiedReplayBuffer:
    """Stratified bucketed replay buffer preventing majority traffic from drowning rare regimes."""

    def __init__(self, max_per_bucket: int = 64) -> None:
        self.max_per_bucket = max(4, max_per_bucket)
        self._buckets: dict[tuple[str, str, str], deque[tuple[np.ndarray, float, float]]] = {}
        self.total_observed = 0

    @staticmethod
    def bucket_key(features: LatencyFeatures) -> tuple[str, str, str]:
        if features.prompt_tokens < 128:
            len_b = "short"
        elif features.prompt_tokens < 512:
            len_b = "medium"
        elif features.prompt_tokens < 2048:
            len_b = "long"
        else:
            len_b = "xlarge"

        load = features.running_reqs + features.waiting_reqs
        if load <= 1:
            load_b = "idle"
        elif load <= 5:
            load_b = "moderate"
        else:
            load_b = "heavy"

        return (features.gpu_profile.value, len_b, load_b)

    def add(self, features: LatencyFeatures, ttft_ms: float, tpot_ms: float) -> tuple[str, str, str]:
        key = self.bucket_key(features)
        if key not in self._buckets:
            self._buckets[key] = deque(maxlen=self.max_per_bucket)
        self._buckets[key].append((features.to_vector(), float(ttft_ms), float(tpot_ms)))
        self.total_observed += 1
        return key

    def dataset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ttfts: list[float] = []
        tpots: list[float] = []
        for bucket in self._buckets.values():
            for vec, ttft, tpot in bucket:
                xs.append(vec)
                ttfts.append(ttft)
                tpots.append(tpot)
        if not xs:
            return np.empty((0, 11)), np.empty(0), np.empty(0)
        return np.vstack(xs), np.array(ttfts, dtype=np.float64), np.array(tpots, dtype=np.float64)

    def bucket_counts(self) -> dict[str, int]:
        return {"/".join(k): len(v) for k, v in self._buckets.items()}

    def __len__(self) -> int:
        return sum(len(v) for v in self._buckets.values())


class OnlineLatencyPredictor:
    """Online TTFT & TPOT predictor with stratified bucketing, periodic retraining, and fallback."""

    def __init__(
        self,
        *,
        min_train_samples: int = 16,
        retrain_every: int = 12,
        max_per_bucket: int = 64,
        prefer_xgboost: bool = True,
        background_training: bool = True,
    ) -> None:
        self.min_train_samples = max(4, min_train_samples)
        self.retrain_every = max(1, retrain_every)
        self.buffer = StratifiedReplayBuffer(max_per_bucket=max_per_bucket)
        self._use_xgboost = prefer_xgboost and XGBOOST_AVAILABLE
        self.background_training = background_training

        # (ttft_model, tpot_model) swapped atomically as one tuple
        self._models: tuple[Any, Any] | None = None
        self._train_task: asyncio.Task[None] | None = None
        self._retrain_pending = False
        self.model_version = 0
        self._samples_since_fit = 0
        self._last_fit_ts: float = 0.0
        self.unavailable: bool = False  # Fault-injection switch to verify automatic fallback

        self._ttft_abs_errors: deque[float] = deque(maxlen=200)
        self._tpot_abs_errors: deque[float] = deque(maxlen=200)

    @staticmethod
    def heuristic_predict(features: LatencyFeatures) -> LatencyPrediction:
        """Zero-dependency analytical fallback used when cold or predictor is unavailable."""
        # Simple conservative heuristic (intentionally hardware-agnostic unless trained!)
        n = max(1, features.uncached_prompt_tokens)
        load = features.running_reqs + features.waiting_reqs
        ttft = 8.0 + 0.045 * n + 1.5e-5 * n * features.prompt_tokens + 6.0 * load
        tpot = 6.0 + 1.2 * load + 0.0004 * features.active_tokens
        return LatencyPrediction(
            ttft_ms=round(max(1.0, ttft), 3),
            tpot_ms=round(max(1.0, tpot), 3),
            source="heuristic_fallback",
            model_version=0,
        )

    def predict(self, features: LatencyFeatures) -> LatencyPrediction:
        models = self._models
        if self.unavailable or models is None:
            return self.heuristic_predict(features)
        ttft_model, tpot_model = models

        try:
            vec = features.to_vector()
            if self._use_xgboost:
                x2d = vec.reshape(1, -1)
                ttft = float(ttft_model.predict(x2d)[0])
                tpot = float(tpot_model.predict(x2d)[0])
                src = "xgboost"
            else:
                ttft = ttft_model.predict_one(vec)
                tpot = tpot_model.predict_one(vec)
                src = "gbdt"
            return LatencyPrediction(
                ttft_ms=round(max(1.0, ttft), 3),
                tpot_ms=round(max(1.0, tpot), 3),
                source=src,
                model_version=self.model_version,
            )
        except Exception:
            return self.heuristic_predict(features)

    def observe(self, features: LatencyFeatures, actual_ttft_ms: float, actual_tpot_ms: float) -> None:
        # Track pre-observation prediction error for online accuracy telemetry
        pred = self.predict(features)
        self._ttft_abs_errors.append(abs(pred.ttft_ms - actual_ttft_ms))
        if actual_tpot_ms > 0:
            self._tpot_abs_errors.append(abs(pred.tpot_ms - actual_tpot_ms))

        self.buffer.add(features, actual_ttft_ms, actual_tpot_ms)
        self._samples_since_fit += 1

        if len(self.buffer) >= self.min_train_samples and (
            self._models is None or self._samples_since_fit >= self.retrain_every
        ):
            self._schedule_retrain()

    @property
    def training_in_progress(self) -> bool:
        return self._train_task is not None and not self._train_task.done()

    def _schedule_retrain(self) -> None:
        if self.training_in_progress:
            self._retrain_pending = True
            return
        loop: asyncio.AbstractEventLoop | None
        try:
            loop = asyncio.get_running_loop() if self.background_training else None
        except RuntimeError:
            loop = None
        if loop is None:
            self.retrain()
            return
        X, y_ttft, y_tpot = self.buffer.dataset()  # snapshot copy; the fit never sees mutation
        self._samples_since_fit = 0
        self._train_task = loop.create_task(self._train_in_thread(X, y_ttft, y_tpot))

    async def _train_in_thread(self, X: np.ndarray, y_ttft: np.ndarray, y_tpot: np.ndarray) -> None:
        try:
            models = await asyncio.to_thread(self._fit, X, y_ttft, y_tpot)
            self._install(models)
        finally:
            if self._retrain_pending:
                self._retrain_pending = False
                self._schedule_after_current()

    def _schedule_after_current(self) -> None:
        with contextlib.suppress(RuntimeError):
            loop = asyncio.get_running_loop()
            X, y_ttft, y_tpot = self.buffer.dataset()
            self._samples_since_fit = 0
            self._train_task = loop.create_task(self._train_in_thread(X, y_ttft, y_tpot))

    async def wait_idle(self) -> None:
        while self.training_in_progress:
            assert self._train_task is not None
            with contextlib.suppress(Exception):
                await self._train_task

    def _fit(self, X: np.ndarray, y_ttft: np.ndarray, y_tpot: np.ndarray) -> tuple[Any, Any]:
        if self._use_xgboost and xgb is not None:
            m_ttft = xgb.XGBRegressor(n_estimators=32, max_depth=4, learning_rate=0.15, verbosity=0)
            m_tpot = xgb.XGBRegressor(n_estimators=32, max_depth=4, learning_rate=0.15, verbosity=0)
            m_ttft.fit(X, y_ttft)
            m_tpot.fit(X, y_tpot)
            return m_ttft, m_tpot
        return (
            NumpyGBDT(n_estimators=24, max_depth=3, learning_rate=0.18).fit(X, y_ttft),
            NumpyGBDT(n_estimators=24, max_depth=3, learning_rate=0.18).fit(X, y_tpot),
        )

    def _install(self, models: tuple[Any, Any]) -> None:
        self._models = models  # single reference assignment = atomic swap
        self.model_version += 1
        self._last_fit_ts = time.time()

    def retrain(self) -> bool:
        """Synchronous refit (used when no event loop is running, e.g. offline scripts)."""
        X, y_ttft, y_tpot = self.buffer.dataset()
        if len(X) < self.min_train_samples:
            return False
        self._samples_since_fit = 0
        self._install(self._fit(X, y_ttft, y_tpot))
        return True

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "xgboost" if self._use_xgboost else "gbdt",
            "unavailable": self.unavailable,
            "model_version": self.model_version,
            "training_in_progress": self.training_in_progress,
            "buffer_size": len(self.buffer),
            "total_observed": self.buffer.total_observed,
            "buckets": self.buffer.bucket_counts(),
            "rolling_ttft_mae_ms": (
                round(float(np.mean(self._ttft_abs_errors)), 3) if self._ttft_abs_errors else None
            ),
            "rolling_tpot_mae_ms": (
                round(float(np.mean(self._tpot_abs_errors)), 3) if self._tpot_abs_errors else None
            ),
            "last_fit_ts": self._last_fit_ts,
        }


class ObservePayload(BaseModel):
    features: LatencyFeatures
    actual_ttft_ms: float
    actual_tpot_ms: float


def create_predictor_app(predictor: OnlineLatencyPredictor | None = None) -> FastAPI:
    """Optional standalone microservice exposing the Online Latency Predictor over HTTP."""
    pred = predictor or OnlineLatencyPredictor()
    app = FastAPI(title="llmd-lite Online Latency Predictor")
    app.state.predictor = pred

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "unavailable" if pred.unavailable else "ok"}

    @app.post("/predict")
    async def predict(features: LatencyFeatures) -> LatencyPrediction:
        return pred.predict(features)

    @app.post("/observe")
    async def observe(body: ObservePayload) -> dict[str, Any]:
        pred.observe(body.features, body.actual_ttft_ms, body.actual_tpot_ms)
        return {"status": "recorded", "model_version": pred.model_version}

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        return pred.stats()

    return app
