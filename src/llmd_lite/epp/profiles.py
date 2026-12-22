"""Named scheduling profiles used by the experiments (and selectable programmatically).

* `random`        kube-proxy (iptables) Service: uniform random endpoint.
* `round-robin`   plain L7 round robin.
* `least-request` Envoy-style least-request on the requests this EPP has in flight.
* `prefix-only`   prefix-cache affinity alone (illustrates hot-spotting).
* `llm-d-default` llm-d Router's default profile: queue (adaptive min-max on the scraped
                  waiting queue) x2, kv-cache-utilization x2, prefix-cache x3, max-score picker.
                  Upstream's default prefix producer is *approximate*; pair this profile with
                  `ApproximatePrefixIndexer` for the faithful default, or with the precise
                  index for llm-d's "precise prefix cache" configuration.
* `llmd-lite`     this project's default: llm-d's scorers and weights, with the queue
                  signal widened to running + waiting + in-flight credit, plus latency,
                  no-hit-LRU and DP-rank scorers. Session affinity is available but weighted 0:
                  with a precise prefix index it is redundant (the prefix scorer already sees a
                  session's history) and its binary bonus ignores load.
"""

from __future__ import annotations

from llmd_lite.epp.scorers import (
    CapacityFilter,
    DPRankScorer,
    HealthyPodFilter,
    KVUtilScorer,
    LatencyScorer,
    LeastRequestScorer,
    MaxScorePicker,
    PrefixCacheScorer,
    QueueDepthScorer,
    RandomPicker,
    RevisionLockstepFilter,
    RoundRobinPicker,
    SchedulerPipeline,
    WeightedScorer,
)
from llmd_lite.epp.server import EndpointPicker

PROFILES = ("random", "round-robin", "least-request", "prefix-only", "llm-d-default", "llmd-lite")


def make_pipeline(
    profile: str,
    epp: EndpointPicker,
    *,
    seed: int = 0,
    weights: dict[str, float] | None = None,
) -> SchedulerPipeline:
    filters = [HealthyPodFilter(), CapacityFilter(), RevisionLockstepFilter()]
    w = {"prefix": 3.0, "queue": 2.0, "kv": 2.0, "latency": 1.0, "session": 0.0, "lru": 0.5, "dp": 1.0}
    w.update(weights or {})
    if profile == "random":
        return SchedulerPipeline(filters=filters, scorers=[], picker=RandomPicker(seed))
    if profile == "round-robin":
        return SchedulerPipeline(filters=filters, scorers=[], picker=RoundRobinPicker())
    if profile == "least-request":
        return SchedulerPipeline(filters=filters, scorers=[WeightedScorer(LeastRequestScorer())], picker=MaxScorePicker(seed))
    if profile == "prefix-only":
        return SchedulerPipeline(
            filters=filters, scorers=[WeightedScorer(PrefixCacheScorer(epp.kv_index))], picker=MaxScorePicker(seed)
        )
    if profile == "llm-d-default":
        return SchedulerPipeline(
            filters=filters,
            scorers=[
                WeightedScorer(QueueDepthScorer(mode="adaptive", signal="waiting"), w["queue"]),
                WeightedScorer(KVUtilScorer(), w["kv"]),
                WeightedScorer(PrefixCacheScorer(epp.kv_index), w["prefix"]),
            ],
            picker=MaxScorePicker(seed),
        )
    if profile == "llmd-lite":
        scorers = [
            WeightedScorer(PrefixCacheScorer(epp.kv_index), w["prefix"]),
            WeightedScorer(QueueDepthScorer(), w["queue"]),
            WeightedScorer(KVUtilScorer(), w["kv"]),
            WeightedScorer(LatencyScorer(epp.predictor, kv_index=epp.kv_index), w["latency"]),
            WeightedScorer(epp.session_scorer, w["session"]),
            WeightedScorer(epp.no_hit_lru, w["lru"]),
            WeightedScorer(DPRankScorer(), w["dp"]),
        ]
        return SchedulerPipeline(filters=filters, scorers=[s for s in scorers if s.weight > 0], picker=MaxScorePicker(seed))
    raise ValueError(f"unknown profile {profile!r}; choose from {PROFILES}")
