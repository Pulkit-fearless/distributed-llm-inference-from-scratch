"""Milestone 1, 4, 6: Pluggable Filter -> Score -> Pick Scheduling Pipeline.

Every scorer normalizes its output to `[0.0, 1.0]` (higher = better candidate) so weights are
cleanly composable across orthogonal signals:
  - `prefix-cache`: KV cache prefix match (Approximate or Precise+Tiered+Speculative)
  - `queue`: penalizes waiting/running queues
  - `kv-util`: penalizes high HBM KV cache utilization
  - `token-load`: penalizes active in-flight tokens
  - `latency`: predicts TTFT + TPOT using Milestone 4's Online Latency Predictor
  - `session-affinity`: sticky routing for multi-turn agentic sessions (`x-llm-d-session-id`)
  - `no-hit-lru`: when prefix hit is 0 everywhere, routes to least-recently-used pod
  - `wide-ep`: rank-aware scoring for Wide-EP (DP attention + EP MoE experts)

Pickers:
  - `max-score`: deterministic argmax
  - `weighted-random`: softmax temperature sampling to break herds
"""

from __future__ import annotations

import math
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from llmd_lite.epp.kv_index import KVIndexBase, PrefixMatch
from llmd_lite.predictor.online_predictor import (
    LatencyFeatures,
    LatencyPrediction,
    OnlineLatencyPredictor,
)
from llmd_lite.protocol.hashing import estimate_tokens
from llmd_lite.protocol.types import ExtProcRequestArrival, PodRole, PodSnapshot


@dataclass
class SchedulingContext:
    request: ExtProcRequestArrival
    prompt_tokens: int
    prefix_matches: dict[str, PrefixMatch] = field(default_factory=dict)
    predictions: dict[str, LatencyPrediction] = field(default_factory=dict)
    selected_dp_ranks: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


class PodFilter(ABC):
    name: str

    @abstractmethod
    def apply(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> list[PodSnapshot]:
        """Return subset of eligible pods."""


class HealthyPodFilter(PodFilter):
    name = "healthy"

    def apply(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> list[PodSnapshot]:
        return [p for p in pods if p.metrics.healthy]


class RoleFilter(PodFilter):
    name = "role"

    def __init__(self, allowed_roles: set[PodRole]) -> None:
        self.allowed_roles = allowed_roles

    def apply(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> list[PodSnapshot]:
        return [p for p in pods if p.spec.role in self.allowed_roles]


class RevisionLockstepFilter(PodFilter):
    """Milestone 6: Guarantees strict model-revision alignment (no v1 P <-> v2 D pairing)."""

    name = "revision-lockstep"

    def __init__(self, required_revision: str | None = None) -> None:
        self.required_revision = required_revision

    def apply(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> list[PodSnapshot]:
        target = self.required_revision or ctx.request.model_revision
        if not target:
            return pods
        return [p for p in pods if p.spec.model_revision == target]


class CapacityFilter(PodFilter):
    name = "capacity"

    def __init__(self, max_gpu_kv_util: float = 0.98) -> None:
        self.max_gpu_kv_util = max_gpu_kv_util

    def apply(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> list[PodSnapshot]:
        eligible = [p for p in pods if p.metrics.gpu_cache_usage_perc < self.max_gpu_kv_util]
        # Fail-open if all pods are at ceiling so flow control handles shedding cleanly
        return eligible or pods


# ---------------------------------------------------------------------------
# Scorers (all output normalized [0.0, 1.0], higher = better)
# ---------------------------------------------------------------------------


class PodScorer(ABC):
    name: str

    @abstractmethod
    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        """Return `{pod_id: score in [0.0, 1.0]}`."""


class PrefixCacheScorer(PodScorer):
    name = "prefix-cache"

    def __init__(self, kv_index: KVIndexBase) -> None:
        self.kv_index = kv_index

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        scores: dict[str, float] = {}
        for p in pods:
            match = self.kv_index.match_prompt(p.pod_id, ctx.request.prompt)
            ctx.prefix_matches[p.pod_id] = match
            scores[p.pod_id] = max(0.0, min(1.0, match.weighted_score))
        return scores


class QueueDepthScorer(PodScorer):
    name = "queue"

    def __init__(self, scale: float = 8.0) -> None:
        self.scale = max(1.0, scale)

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        # Higher queue depth -> lower score; uses relative + absolute damping
        max_q = max((p.queue_depth for p in pods), default=0)
        denom = max(self.scale, float(max_q))
        return {p.pod_id: max(0.0, 1.0 - (p.queue_depth / denom)) for p in pods}


class KVUtilScorer(PodScorer):
    name = "kv-util"

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        return {
            p.pod_id: max(0.0, min(1.0, 1.0 - p.metrics.gpu_cache_usage_perc))
            for p in pods
        }


class TokenLoadScorer(PodScorer):
    name = "token-load"

    def __init__(self, max_tokens_scale: int = 8192) -> None:
        self.max_tokens_scale = max(256, max_tokens_scale)

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        max_t = max((p.metrics.active_tokens for p in pods), default=0)
        denom = max(float(self.max_tokens_scale), float(max_t))
        return {
            p.pod_id: max(0.0, 1.0 - (p.metrics.active_tokens / denom))
            for p in pods
        }


class LatencyScorer(PodScorer):
    """Milestone 4: Uses OnlineLatencyPredictor to score pods by predicted TTFT & TPOT."""

    name = "latency"

    def __init__(
        self,
        predictor: OnlineLatencyPredictor,
        *,
        kv_index: KVIndexBase | None = None,
        ttft_weight: float = 0.65,
        tpot_weight: float = 0.35,
    ) -> None:
        self.predictor = predictor
        self.kv_index = kv_index
        self.ttft_weight = ttft_weight
        self.tpot_weight = tpot_weight

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        costs: dict[str, float] = {}
        target_ttft = ctx.request.target_slo_ttft_ms or 150.0
        target_tpot = ctx.request.target_slo_tpot_ms or 25.0

        for p in pods:
            match = ctx.prefix_matches.get(p.pod_id)
            if match is None and self.kv_index is not None:
                match = self.kv_index.match_prompt(p.pod_id, ctx.request.prompt)
                ctx.prefix_matches[p.pod_id] = match
            hit_ratio = match.hit_ratio if match else 0.0
            uncached = max(1, int(ctx.prompt_tokens * (1.0 - hit_ratio)))
            feats = LatencyFeatures(
                prompt_tokens=ctx.prompt_tokens,
                uncached_prompt_tokens=uncached,
                prefix_hit_ratio=hit_ratio,
                max_tokens=ctx.request.max_tokens,
                running_reqs=p.metrics.num_requests_running,
                waiting_reqs=p.metrics.num_requests_waiting,
                gpu_kv_util=p.metrics.gpu_cache_usage_perc,
                active_tokens=p.metrics.active_tokens,
                gpu_profile=p.spec.gpu_profile,
                tp_size=p.spec.tp_size,
            )
            pred = self.predictor.predict(feats)
            ctx.predictions[p.pod_id] = pred
            norm_cost = self.ttft_weight * (pred.ttft_ms / target_ttft) + self.tpot_weight * (
                pred.tpot_ms / target_tpot
            )
            costs[p.pod_id] = norm_cost

        # Convert relative cost into normalized [0, 1] score (lower latency -> higher score)
        max_cost = max(costs.values(), default=1.0)
        min_cost = min(costs.values(), default=0.0)
        span = max(max_cost - min_cost, 1e-6)
        if max_cost - min_cost < 1e-4:
            return {pid: 1.0 for pid in costs}
        return {pid: max(0.0, min(1.0, 1.0 - (c - min_cost) / span)) for pid, c in costs.items()}


class SessionAffinityScorer(PodScorer):
    """Sticky routing for multi-turn agentic sessions via `x-llm-d-session-id`."""

    name = "session-affinity"

    def __init__(self, ttl_s: float = 300.0) -> None:
        self.ttl_s = ttl_s
        self._sessions: dict[str, tuple[str, float]] = {}

    def record_session(self, session_id: str | None, pod_id: str) -> None:
        if session_id:
            self._sessions[session_id] = (pod_id, time.time() + self.ttl_s)

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        sid = ctx.request.session_id
        if not sid or sid not in self._sessions:
            return {p.pod_id: 0.0 for p in pods}
        target_pod, expiry = self._sessions[sid]
        if expiry < time.time():
            self._sessions.pop(sid, None)
            return {p.pod_id: 0.0 for p in pods}
        return {p.pod_id: 1.0 if p.pod_id == target_pod else 0.0 for p in pods}


class NoHitLRUScorer(PodScorer):
    """When prefix cache hit == 0 on all pods, pick the least-recently-used pod.

    Prevents new cold prompts from clobbering warm KV caches on recently-active pods!
    """

    name = "no-hit-lru"

    def __init__(self) -> None:
        self._last_used: dict[str, float] = {}

    def record_used(self, pod_id: str) -> None:
        self._last_used[pod_id] = time.time()

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        # Only activate when there is no prefix cache hit on any candidate
        any_hit = any(
            (ctx.prefix_matches.get(p.pod_id) and ctx.prefix_matches[p.pod_id].matched_blocks > 0)
            for p in pods
        )
        if any_hit or len(pods) <= 1:
            return {p.pod_id: 0.5 for p in pods}

        ordered = sorted(pods, key=lambda p: self._last_used.get(p.pod_id, 0.0))
        n = len(ordered)
        return {p.pod_id: (n - 1 - idx) / max(1, n - 1) for idx, p in enumerate(ordered)}


class WideEPRankScorer(PodScorer):
    """Milestone 6: Rank-aware scorer for Wide-EP (Data-Parallel Attention + Expert-Parallel MoE).

    Scores each pod by its best DP rank: rewarding high MoE `hot_experts` overlap with
    `request.target_experts` and low per-rank active attention load.
    """

    name = "wide-ep"

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        scores: dict[str, float] = {}
        target_experts = set(ctx.request.target_experts)

        for p in pods:
            ranks = p.metrics.wide_ep_ranks
            if not ranks:
                scores[p.pod_id] = 0.5
                continue

            best_rank_score = -1.0
            best_rank_id = ranks[0].dp_rank
            for r in ranks:
                load_score = max(0.0, 1.0 - (r.active_requests / 8.0))
                if target_experts and r.hot_experts:
                    overlap = len(target_experts.intersection(r.hot_experts)) / len(target_experts)
                else:
                    overlap = 0.5
                rank_score = 0.55 * overlap + 0.45 * load_score
                if rank_score > best_rank_score:
                    best_rank_score = rank_score
                    best_rank_id = r.dp_rank

            ctx.selected_dp_ranks[p.pod_id] = best_rank_id
            scores[p.pod_id] = max(0.0, min(1.0, best_rank_score))
        return scores


# ---------------------------------------------------------------------------
# Pickers
# ---------------------------------------------------------------------------


class PodPicker(ABC):
    name: str

    @abstractmethod
    def pick(self, scored: dict[str, float]) -> str:
        """Select one pod_id from `{pod_id: total_score}`."""


class MaxScorePicker(PodPicker):
    name = "max-score"

    def pick(self, scored: dict[str, float]) -> str:
        return max(scored.items(), key=lambda kv: kv[1])[0]


class WeightedRandomPicker(PodPicker):
    """Softmax temperature sampling over pod scores to mitigate hot-spotting herds."""

    name = "weighted-random"

    def __init__(self, temperature: float = 0.15, seed: int | None = None) -> None:
        self.temperature = max(1e-4, temperature)
        self._rng = random.Random(seed)

    def pick(self, scored: dict[str, float]) -> str:
        items = list(scored.items())
        max_s = max(v for _, v in items)
        weights = [math.exp((v - max_s) / self.temperature) for _, v in items]
        total = sum(weights)
        r = self._rng.random() * total
        acc = 0.0
        for (pid, _), w in zip(items, weights, strict=True):
            acc += w
            if r <= acc:
                return pid
        return items[-1][0]


# ---------------------------------------------------------------------------
# Composable Filter -> Score -> Pick Pipeline
# ---------------------------------------------------------------------------


@dataclass
class WeightedScorer:
    scorer: PodScorer
    weight: float = 1.0


@dataclass
class ScheduleResult:
    pod: PodSnapshot
    total_scores: dict[str, float]
    per_scorer: dict[str, dict[str, float]]
    context: SchedulingContext


class SchedulerPipeline:
    """Executes Filter -> Score -> Pick over a pool of PodSnapshots."""

    def __init__(
        self,
        *,
        filters: list[PodFilter] | None = None,
        scorers: list[WeightedScorer] | None = None,
        picker: PodPicker | None = None,
    ) -> None:
        self.filters: list[PodFilter] = filters or [HealthyPodFilter(), CapacityFilter()]
        self.scorers: list[WeightedScorer] = scorers or []
        self.picker: PodPicker = picker or MaxScorePicker()

    def schedule(
        self,
        pods: list[PodSnapshot],
        request: ExtProcRequestArrival,
        *,
        extra_filters: list[PodFilter] | None = None,
    ) -> ScheduleResult | None:
        ctx = SchedulingContext(
            request=request,
            prompt_tokens=max(1, estimate_tokens(request.prompt)),
        )
        candidates = list(pods)
        for flt in list(self.filters) + list(extra_filters or []):
            candidates = flt.apply(candidates, ctx)
            if not candidates:
                return None

        total_scores: dict[str, float] = {p.pod_id: 0.0 for p in candidates}
        per_scorer: dict[str, dict[str, float]] = {}
        weight_sum = sum(ws.weight for ws in self.scorers) or 1.0

        for ws in self.scorers:
            s_map = ws.scorer.score(candidates, ctx)
            per_scorer[ws.scorer.name] = s_map
            for pid, val in s_map.items():
                total_scores[pid] = total_scores.get(pid, 0.0) + (val * ws.weight) / weight_sum

        chosen_id = self.picker.pick(total_scores)
        chosen = next(p for p in candidates if p.pod_id == chosen_id)
        return ScheduleResult(
            pod=chosen,
            total_scores=total_scores,
            per_scorer=per_scorer,
            context=ctx,
        )
