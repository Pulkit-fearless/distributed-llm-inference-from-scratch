"""SLO-aware autoscaling: llm-d's KEDA control law, plus a naive baseline for comparison.

The signal (first principles): utilization is a poor proxy for LLM serving health; what the
user feels is tail latency against the SLO. llm-d's SLO-aware guide
(llm-d/llm-d docs/architecture/autoscaling/slo-aware-keda.md) turns pool P90 TTFT/TPOT into

    s_raw = max(P90_TTFT / S_ttft, P90_TPOT / S_tpot)          (0 when there is no traffic)
    s     = avg_over_time(min(s_raw, C))[45s],   C = 2.0

and maps it to replicas with hysteresis and an in-flight credit (n = provisioned, r = ready):

    d = n + ceil(n * (s * c / theta_up - 1))   if s > theta_up   (c = r/n while pods warm up)
    d = n - floor(n * (1 - s / theta_dn))      if s < theta_dn   (uncredited)
    d = n                                      otherwise          (theta_up=0.55, theta_dn=0.40)

followed by the HPA `behavior` block (fast up: max(100%, 4 pods) per 60 s with a 30 s
min-stabilization; slow down: 1 pod per 120 s with a 180 s max-stabilization). The
thresholds sit far below 1.0 on purpose: latency is flat until the queueing knee and then
goes vertical, so a ratio rule that waits for s = 1 reacts after the SLO budget is burned,
and `ceil(n * s)` mis-sizes because latency is not proportional to load near capacity.

Signal source in this project: the EPP's pool-level P90 of *proxy-measured* TTFT (which
includes EPP flow-control queue time) and TPOT, so requests held in flow control are not
hidden from the autoscaler. (`EndpointPicker.scaling_signals()`.)

`LatencyRatioAutoscaler` is the naive HPA ratio rule `ceil(n * s)` with a ~1.0 target and no
credit/hysteresis; it is kept only as the baseline experiments/06 compares against.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass
class AutoscalerConfig:
    target_ttft_ms: float = 1000.0
    target_tpot_ms: float = 50.0
    clamp_max: float = 2.0
    window_seconds: float = 45.0
    theta_up: float = 0.55
    theta_down: float = 0.40
    min_replicas: int = 1
    max_replicas: int = 16
    # HPA behavior from the llm-d SLO-aware guide
    up_stabilization_s: float = 30.0
    up_max_percent: float = 1.0
    up_min_pods: int = 4
    up_period_s: float = 60.0
    down_stabilization_s: float = 180.0
    down_pods: int = 1
    down_period_s: float = 120.0


@dataclass
class ScalingDecision:
    timestamp: float
    provisioned: int
    ready: int
    desired_replicas: int
    formula_replicas: int
    p90_ttft_ms: float
    p90_tpot_ms: float
    s_raw: float
    s_ma: float
    reason: str


class SLOAwareAutoscaler:
    """llm-d SLO-aware KEDA control law + HPA stabilization/rate limits."""

    def __init__(self, config: AutoscalerConfig | None = None) -> None:
        self.config = config or AutoscalerConfig()
        self._window: deque[tuple[float, float]] = deque()
        self._recommendations: deque[tuple[float, int]] = deque()
        self._changes: deque[tuple[float, int]] = deque()
        self.history: list[ScalingDecision] = []

    def saturation(self, p90_ttft_ms: float, p90_tpot_ms: float) -> float:
        cfg = self.config
        if p90_ttft_ms <= 0 and p90_tpot_ms <= 0:
            return 0.0
        return max(p90_ttft_ms / cfg.target_ttft_ms, p90_tpot_ms / cfg.target_tpot_ms)

    def formula(self, s: float, n: int, r: int) -> tuple[int, str]:
        cfg = self.config
        c = r / n if 0 < r < n else 1.0
        if s > cfg.theta_up:
            return n + math.ceil(n * (s * c / cfg.theta_up - 1.0)), f"scale_up (s={s:.2f}, credit={c:.2f})"
        if s < cfg.theta_down:
            return n - math.floor(n * (1.0 - s / cfg.theta_down)), f"scale_down (s={s:.2f})"
        return n, f"hold (s={s:.2f} in hysteresis band)"

    def evaluate(
        self,
        *,
        provisioned: int,
        ready: int,
        p90_ttft_ms: float,
        p90_tpot_ms: float,
        now: float,
    ) -> ScalingDecision:
        cfg = self.config
        n = max(1, provisioned)
        s_raw = self.saturation(p90_ttft_ms, p90_tpot_ms)
        self._window.append((now, min(s_raw, cfg.clamp_max)))
        while self._window and self._window[0][0] < now - cfg.window_seconds:
            self._window.popleft()
        s = sum(v for _, v in self._window) / len(self._window)

        d, reason = self.formula(s, n, ready)
        d = max(cfg.min_replicas, min(cfg.max_replicas, d))
        self._recommendations.append((now, d))
        horizon = max(cfg.up_stabilization_s, cfg.down_stabilization_s)
        while self._recommendations and self._recommendations[0][0] < now - horizon:
            self._recommendations.popleft()

        desired = n
        if d > n:
            stab = min(v for t, v in self._recommendations if t >= now - cfg.up_stabilization_s)
            added = sum(dl for t, dl in self._changes if dl > 0 and t >= now - cfg.up_period_s)
            limit = max(math.ceil(n * cfg.up_max_percent), cfg.up_min_pods) - added
            desired = n + max(0, min(stab - n, limit))
        elif d < n:
            stab = max(v for t, v in self._recommendations if t >= now - cfg.down_stabilization_s)
            removed = -sum(dl for t, dl in self._changes if dl < 0 and t >= now - cfg.down_period_s)
            limit = cfg.down_pods - removed
            desired = n - max(0, min(n - stab, limit))
        desired = max(cfg.min_replicas, min(cfg.max_replicas, desired))
        if desired != n:
            self._changes.append((now, desired - n))

        decision = ScalingDecision(
            timestamp=now,
            provisioned=n,
            ready=ready,
            desired_replicas=desired,
            formula_replicas=d,
            p90_ttft_ms=p90_ttft_ms,
            p90_tpot_ms=p90_tpot_ms,
            s_raw=round(s_raw, 4),
            s_ma=round(s, 4),
            reason=reason,
        )
        self.history.append(decision)
        return decision


class LatencyRatioAutoscaler:
    """Naive baseline: HPA ratio rule on latency, `desired = ceil(n * s)` around s = 1.0.

    No hysteresis band below the knee, no ready-replica credit (so it keeps asking for more
    while cold pods warm up) and symmetric, immediate scale-down.
    """

    def __init__(self, config: AutoscalerConfig | None = None, tolerance: float = 0.1) -> None:
        self.config = config or AutoscalerConfig()
        self.tolerance = tolerance
        self.history: list[ScalingDecision] = []

    def evaluate(
        self, *, provisioned: int, ready: int, p90_ttft_ms: float, p90_tpot_ms: float, now: float
    ) -> ScalingDecision:
        cfg = self.config
        n = max(1, provisioned)
        s = 0.0
        if p90_ttft_ms > 0 or p90_tpot_ms > 0:
            s = max(p90_ttft_ms / cfg.target_ttft_ms, p90_tpot_ms / cfg.target_tpot_ms)
        d = n if abs(s - 1.0) <= self.tolerance else math.ceil(n * s)
        d = max(cfg.min_replicas, min(cfg.max_replicas, d))
        decision = ScalingDecision(now, n, ready, d, d, p90_ttft_ms, p90_tpot_ms, round(s, 4), round(s, 4), "ratio")
        self.history.append(decision)
        return decision
