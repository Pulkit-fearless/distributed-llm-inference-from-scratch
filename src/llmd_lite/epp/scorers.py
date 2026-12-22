"""Pluggable Filter -> Score -> Pick scheduling pipeline.

Every scorer returns a score in [0, 1] (higher = better). Two normalisation styles exist and
neither is free:
  * *adaptive* (min-max over the candidates, llm-d's default queue scorer): best/worst
    candidate always get 1/0, so a 1-request difference is a full swing. It keeps the load
    signal strong at any load level (good for spreading), but exaggerates noise when
    candidates are nearly equal — which is why it is wrong for *continuous* signals such as
    predicted latency (a 0.1 ms difference would become a full swing).
  * *absolute*: a fixed transform such as `1 / (1 + x / scale)`. Small differences stay
    small, but the score flattens as x grows, so at high load a queue signal expressed this
    way is out-voted by fixed-range signals (KV utilisation) and requests herd (exp. 02/07).
Choice here: queue depth (an integer count) uses adaptive; predicted latency uses an
absolute transform in SLO units: `cost = w_ttft * TTFT/SLO_ttft + w_tpot * TPOT/SLO_tpot`,
`score = 1 / (1 + cost)`. Weights are comparable only up to these transforms;
experiments/07 sweeps them.

Per-request work (tokenization, block hashing, prefix matching) is done once and cached on
`SchedulingContext`, which is shared by every scorer and by both P/D pipelines.
"""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

from llmd_lite import clock
from llmd_lite.epp.kv_index import KVIndexBase, PrefixMatch
from llmd_lite.predictor.online_predictor import (
    LatencyFeatures,
    LatencyPrediction,
    OnlineLatencyPredictor,
)
from llmd_lite.protocol.prompt import PreparedPrompt, PromptProcessor
from llmd_lite.protocol.types import ExtProcRequestArrival, PodRole, PodSnapshot

_DEFAULT_PROCESSOR = PromptProcessor()


@dataclass
class SchedulingContext:
    request: ExtProcRequestArrival
    prompt: PreparedPrompt
    prefix_matches: dict[str, PrefixMatch] = field(default_factory=dict)
    predictions: dict[str, LatencyPrediction] = field(default_factory=dict)
    selected_dp_ranks: dict[str, int] = field(default_factory=dict)

    @classmethod
    def build(
        cls, request: ExtProcRequestArrival, processor: PromptProcessor | None = None
    ) -> SchedulingContext:
        proc = processor or _DEFAULT_PROCESSOR
        return cls(request=request, prompt=proc.prepare(prompt=request.prompt, messages=request.messages))

    @property
    def prompt_tokens(self) -> int:
        return max(1, self.prompt.num_tokens)

    def match(self, kv_index: KVIndexBase, pod: PodSnapshot) -> PrefixMatch:
        m = self.prefix_matches.get(pod.pod_id)
        if m is None:
            m = kv_index.match(pod.pod_id, self.prompt, pod.kv_namespace)
            self.prefix_matches[pod.pod_id] = m
        return m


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
    """Keep only pods of the request's rollout revision (never pair v1 P with v2 D)."""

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
        # Fail-open if all pods are at the ceiling so flow control handles shedding
        return eligible or pods


# ---------------------------------------------------------------------------
# Scorers (all output in [0.0, 1.0], higher = better)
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
        return {
            p.pod_id: max(0.0, min(1.0, ctx.match(self.kv_index, p).weighted_score)) for p in pods
        }


def _adaptive_lower_is_better(values: dict[str, float]) -> dict[str, float]:
    lo, hi = min(values.values(), default=0.0), max(values.values(), default=0.0)
    if hi - lo <= 0:
        return {k: 1.0 for k in values}
    return {k: (hi - v) / (hi - lo) for k, v in values.items()}


class QueueDepthScorer(PodScorer):
    """Queue pressure, lower is better.

    signal:  `waiting` = the scraped waiting queue (llm-d's default queue scorer);
             `load`    = running + waiting + in-flight credit (requests this EPP dispatched
                         that the last scrape can't show yet), which also sees load below the
                         server's batch limit and is robust to scrape lag.
    mode:    `adaptive` = min-max over the candidates (llm-d's default);
             `absolute` = 1 / (1 + x / scale). Absolute scores flatten as x grows, so at high
                         load the queue signal gets weaker than fixed-range signals such as
                         KV utilisation -> herding (see experiments/02 and 07).
    """

    name = "queue"

    def __init__(
        self,
        scale: float = 4.0,
        *,
        mode: Literal["absolute", "adaptive"] = "adaptive",
        signal: Literal["waiting", "load"] = "load",
    ) -> None:
        self.scale = max(1e-6, scale)
        self.mode = mode
        self.signal = signal

    def _value(self, p: PodSnapshot) -> float:
        if self.signal == "waiting":
            return float(p.metrics.num_requests_waiting)
        return float(p.queue_depth + p.inflight_credit)

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        values = {p.pod_id: self._value(p) for p in pods}
        if self.mode == "adaptive":
            return _adaptive_lower_is_better(values)
        return {pid: 1.0 / (1.0 + v / self.scale) for pid, v in values.items()}


class LeastRequestScorer(PodScorer):
    """Envoy-style least-request: fewest requests this EPP has in flight on the pod."""

    name = "least-request"

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        return {p.pod_id: 1.0 / (1.0 + p.in_flight) for p in pods}


class KVUtilScorer(PodScorer):
    name = "kv-util"

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        return {p.pod_id: max(0.0, min(1.0, 1.0 - p.metrics.gpu_cache_usage_perc)) for p in pods}


class TokenLoadScorer(PodScorer):
    name = "token-load"

    def __init__(self, scale_tokens: float = 8192.0) -> None:
        self.scale_tokens = max(1.0, scale_tokens)

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        return {p.pod_id: 1.0 / (1.0 + p.metrics.active_tokens / self.scale_tokens) for p in pods}


class LatencyScorer(PodScorer):
    """Scores pods by predicted TTFT/TPOT expressed in units of the request's SLOs."""

    name = "latency"

    def __init__(
        self,
        predictor: OnlineLatencyPredictor,
        *,
        kv_index: KVIndexBase | None = None,
        ttft_weight: float = 0.65,
        tpot_weight: float = 0.35,
        default_slo_ttft_ms: float = 500.0,
        default_slo_tpot_ms: float = 50.0,
    ) -> None:
        self.predictor = predictor
        self.kv_index = kv_index
        self.ttft_weight = ttft_weight
        self.tpot_weight = tpot_weight
        self.default_slo_ttft_ms = default_slo_ttft_ms
        self.default_slo_tpot_ms = default_slo_tpot_ms

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        slo_ttft = ctx.request.target_slo_ttft_ms or self.default_slo_ttft_ms
        slo_tpot = ctx.request.target_slo_tpot_ms or self.default_slo_tpot_ms
        scores: dict[str, float] = {}
        for p in pods:
            hit_ratio = ctx.match(self.kv_index, p).hit_ratio if self.kv_index is not None else 0.0
            feats = LatencyFeatures(
                prompt_tokens=ctx.prompt_tokens,
                uncached_prompt_tokens=max(1, int(ctx.prompt_tokens * (1.0 - hit_ratio))),
                prefix_hit_ratio=hit_ratio,
                max_tokens=ctx.request.max_tokens,
                running_reqs=p.metrics.num_requests_running,
                waiting_reqs=p.effective_waiting,
                gpu_kv_util=p.metrics.gpu_cache_usage_perc,
                active_tokens=p.metrics.active_tokens,
                gpu_profile=p.spec.gpu_profile,
                tp_size=p.spec.tp_size,
            )
            pred = self.predictor.predict(feats)
            ctx.predictions[p.pod_id] = pred
            cost = self.ttft_weight * pred.ttft_ms / slo_ttft + self.tpot_weight * pred.tpot_ms / slo_tpot
            scores[p.pod_id] = 1.0 / (1.0 + max(0.0, cost))
        return scores


class SessionAffinityScorer(PodScorer):
    """Sticky routing for multi-turn sessions (`x-session-id`, namespaced by tenant at the proxy)."""

    name = "session-affinity"

    def __init__(self, ttl_s: float = 300.0, max_sessions: int = 100_000) -> None:
        self.ttl_s = ttl_s
        self.max_sessions = max_sessions
        self._sessions: dict[str, tuple[str, float]] = {}

    def record_session(self, session_id: str | None, pod_id: str) -> None:
        if not session_id:
            return
        now = clock.now()
        if len(self._sessions) >= self.max_sessions:
            for sid in [s for s, (_, exp) in self._sessions.items() if exp < now]:
                del self._sessions[sid]
        self._sessions[session_id] = (pod_id, now + self.ttl_s)

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        sid = ctx.request.session_id
        entry = self._sessions.get(sid) if sid else None
        if entry is None:
            return {p.pod_id: 0.0 for p in pods}
        target_pod, expiry = entry
        if expiry < clock.now():
            self._sessions.pop(sid, None)  # type: ignore[arg-type]
            return {p.pod_id: 0.0 for p in pods}
        return {p.pod_id: 1.0 if p.pod_id == target_pod else 0.0 for p in pods}


class NoHitLRUScorer(PodScorer):
    """When no candidate has a prefix hit, prefer the least-recently-used pod so cold prompts
    spread out instead of clobbering warm caches."""

    name = "no-hit-lru"

    def __init__(self, kv_index: KVIndexBase | None = None) -> None:
        self.kv_index = kv_index
        self._last_used: dict[str, float] = {}

    def record_used(self, pod_id: str) -> None:
        self._last_used[pod_id] = clock.now()

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        if self.kv_index is not None:
            any_hit = any(ctx.match(self.kv_index, p).matched_blocks > 0 for p in pods)
        else:
            any_hit = any(m.matched_blocks > 0 for m in ctx.prefix_matches.values())
        if any_hit or len(pods) <= 1:
            return {p.pod_id: 0.5 for p in pods}
        ordered = sorted(pods, key=lambda p: self._last_used.get(p.pod_id, 0.0))
        n = len(ordered)
        return {p.pod_id: (n - 1 - idx) / max(1, n - 1) for idx, p in enumerate(ordered)}


class DPRankScorer(PodScorer):
    """Data-parallel rank selection for wide-EP pods, by load only.

    Picks each pod's least-loaded DP attention rank (running + waiting) and scores the pod by
    that rank's load. There is deliberately no "expert affinity": MoE experts are chosen per
    token, per layer, at runtime by the gate, and in wide-EP every rank's tokens reach experts
    on all EP ranks, so a request carries no stable expert preference to route on.
    """

    name = "dp-rank"

    def __init__(self, scale: float = 4.0) -> None:
        self.scale = max(1e-6, scale)

    def score(self, pods: list[PodSnapshot], ctx: SchedulingContext) -> dict[str, float]:
        scores: dict[str, float] = {}
        for p in pods:
            ranks = p.metrics.dp_ranks
            if not ranks:
                scores[p.pod_id] = 0.5
                continue
            best = min(ranks, key=lambda r: (r.active_requests + r.waiting_requests, r.dp_rank))
            ctx.selected_dp_ranks[p.pod_id] = best.dp_rank
            load = best.active_requests + best.waiting_requests
            scores[p.pod_id] = 1.0 / (1.0 + load / self.scale)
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
    """Argmax with a random tie-break (a fixed tie-break would herd onto the first pod)."""

    name = "max-score"

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def pick(self, scored: dict[str, float]) -> str:
        best = max(scored.values())
        ties = [pid for pid, v in scored.items() if v >= best - 1e-12]
        return ties[0] if len(ties) == 1 else self._rng.choice(ties)


class WeightedRandomPicker(PodPicker):
    """Softmax temperature sampling over pod scores to mitigate herding."""

    name = "weighted-random"

    def __init__(self, temperature: float = 0.15, seed: int | None = None) -> None:
        self.temperature = max(1e-4, temperature)
        self._rng = random.Random(seed)

    def pick(self, scored: dict[str, float]) -> str:
        items = list(scored.items())
        max_s = max(v for _, v in items)
        weights = [math.exp((v - max_s) / self.temperature) for _, v in items]
        r = self._rng.random() * sum(weights)
        acc = 0.0
        for (pid, _), w in zip(items, weights, strict=True):
            acc += w
            if r <= acc:
                return pid
        return items[-1][0]


class RoundRobinPicker(PodPicker):
    """Ignores scores; cycles through candidates (what a plain L4/L7 balancer does)."""

    name = "round-robin"

    def __init__(self) -> None:
        self._i = 0

    def pick(self, scored: dict[str, float]) -> str:
        ids = sorted(scored)
        pid = ids[self._i % len(ids)]
        self._i += 1
        return pid


class RandomPicker(PodPicker):
    """Ignores scores; uniform random (kube-proxy iptables-mode Service behaviour)."""

    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def pick(self, scored: dict[str, float]) -> str:
        return self._rng.choice(sorted(scored))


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
        self.filters: list[PodFilter] = filters if filters is not None else [HealthyPodFilter(), CapacityFilter()]
        self.scorers: list[WeightedScorer] = scorers or []
        self.picker: PodPicker = picker or MaxScorePicker()

    def schedule(
        self,
        pods: list[PodSnapshot],
        request: ExtProcRequestArrival | SchedulingContext,
        *,
        extra_filters: list[PodFilter] | None = None,
    ) -> ScheduleResult | None:
        ctx = request if isinstance(request, SchedulingContext) else SchedulingContext.build(request)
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
                total_scores[pid] += (val * ws.weight) / weight_sum

        chosen_id = self.picker.pick(total_scores)
        chosen = next(p for p in candidates if p.pod_id == chosen_id)
        return ScheduleResult(pod=chosen, total_scores=total_scores, per_scorer=per_scorer, context=ctx)
