"""Milestone 6: SLO-Aware KEDA Autoscaler Control Law.

First principles:
CPU/GPU utilization is a poor autoscaling signal for LLM serving:
- A decode pod can sit at 95% GPU memory bandwidth while delivering a crisp 15ms TPOT, OR
  sit at 35% GPU SM utilization while P90 TTFT spikes to 900ms due to long-prompt queueing.
- `llm-d` scales directly on **tail latency SLO ratios** (P90 TTFT & P90 TPOT):

      s_raw     = max(P90_TTFT / S_ttft, P90_TPOT / S_tpot)
      s_clamped = clamp(s_raw, s_min, C)         # C = 2.0 prevents explosive over-scaling
      s_ma      = moving_average(s_clamped, window = 45s)
      desired   = clamp(ceil(current_replicas * s_ma), min_replicas, max_replicas)

The 45-second moving average filters brief micro-bursts while the `C = 2.0` clamp bounds
step size to at most doubling replicas per scaling interval.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class AutoscalerConfig:
    target_ttft_ms: float = 150.0
    target_tpot_ms: float = 25.0
    clamp_max: float = 2.0  # C = 2.0 upper clamp
    clamp_min: float = 0.5  # Smooth scale-down floor
    window_seconds: float = 45.0  # 45s moving average window
    min_replicas: int = 1
    max_replicas: int = 16
    # Deadband around 1.0 to avoid thrashing on tiny noise
    scale_up_threshold: float = 1.05
    scale_down_threshold: float = 0.75


@dataclass
class ScalingDecision:
    timestamp: float
    current_replicas: int
    desired_replicas: int
    p90_ttft_ms: float
    p90_tpot_ms: float
    s_raw: float
    s_clamped: float
    s_ma: float
    reason: str


class SLOAwareAutoscaler:
    """Implements the llm-d / KEDA SLO-aware autoscaling control law."""

    def __init__(self, config: AutoscalerConfig | None = None) -> None:
        self.config = config or AutoscalerConfig()
        # (timestamp_s, s_clamped)
        self._window: deque[tuple[float, float]] = deque()
        self.history: list[ScalingDecision] = []

    def evaluate(
        self,
        *,
        current_replicas: int,
        p90_ttft_ms: float,
        p90_tpot_ms: float,
        now: float | None = None,
    ) -> ScalingDecision:
        ts = time.time() if now is None else now
        cfg = self.config

        ttft_ratio = max(0.0, p90_ttft_ms) / max(1e-6, cfg.target_ttft_ms)
        tpot_ratio = max(0.0, p90_tpot_ms) / max(1e-6, cfg.target_tpot_ms)
        s_raw = max(ttft_ratio, tpot_ratio)
        s_clamped = min(cfg.clamp_max, max(cfg.clamp_min, s_raw))

        # Maintain 45-second sliding moving average window
        self._window.append((ts, s_clamped))
        cutoff = ts - cfg.window_seconds
        while self._window and self._window[0][0] < cutoff:
            self._window.popleft()

        s_ma = sum(val for _, val in self._window) / len(self._window)

        if s_ma >= cfg.scale_up_threshold:
            raw_desired = math.ceil(current_replicas * s_ma)
            desired = min(cfg.max_replicas, max(current_replicas + 1, raw_desired))
            reason = f"scale_up: s_ma={s_ma:.2f} >= {cfg.scale_up_threshold}"
        elif s_ma <= cfg.scale_down_threshold and current_replicas > cfg.min_replicas:
            raw_desired = math.ceil(current_replicas * s_ma)
            desired = max(cfg.min_replicas, min(current_replicas - 1, raw_desired))
            reason = f"scale_down: s_ma={s_ma:.2f} <= {cfg.scale_down_threshold}"
        else:
            desired = max(cfg.min_replicas, min(cfg.max_replicas, current_replicas))
            reason = f"hold: s_ma={s_ma:.2f} within deadband"

        decision = ScalingDecision(
            timestamp=ts,
            current_replicas=current_replicas,
            desired_replicas=desired,
            p90_ttft_ms=p90_ttft_ms,
            p90_tpot_ms=p90_tpot_ms,
            s_raw=round(s_raw, 4),
            s_clamped=round(s_clamped, 4),
            s_ma=round(s_ma, 4),
            reason=reason,
        )
        self.history.append(decision)
        return decision
