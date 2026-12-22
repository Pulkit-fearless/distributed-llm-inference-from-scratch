"""Lockstep P/D revision rollout: a simplified model of LWS `DisaggregatedSet` + rollout screener.

Upstream: `DisaggregatedSet` is a Kubernetes SIG Apps / LeaderWorkerSet API that rolls all
roles of a P/D (or wide-EP) topology as one versioned slice, and the llm-d Router's rollout
screener keeps requests from pairing roles of different revisions (the selected revision is
carried between phases in `x-llm-d-disagg-revision`). This module models only the routing
invariant and a weighted canary split; it does not create pods, slices or LWS objects.

First principles:
Why is a naive Kubernetes Deployment rolling update catastrophic for P/D disaggregation?
- In P/D disaggregation, Prefill writes raw KV cache tensors (exact head_dim, RoPE base,
  FP8/FP16 quantization, GQA layout, layer count) directly into Decode's HBM.
- If Prefill rolls to `v2` before Decode (or vice versa), pairing a `v1` Prefill pod with a
  `v2` Decode pod produces silent gibberish or crashes!
- A `DisaggregatedSet` coordinates **lockstep revision pairs**:
  1. Scale up BOTH `v2` Prefill AND `v2` Decode together as an atomic `RevisionPair`.
  2. Never shift traffic to `v2` until the entire `v2` pair passes readiness.
  3. Enforce `RevisionLockstepFilter` in EPP so every request routed to a `v2` Decode pod is
     ONLY ever paired with a `v2` Prefill pod (zero cross-revision pairings).
  4. Gradually shift traffic (`0% -> 25% -> 50% -> 100%`) and only drain `v1` once `v2` holds 100%.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from llmd_lite.protocol.types import ExtProcRouteDecision, PodRole, PodSnapshot, PodSpec


@dataclass
class RevisionPair:
    revision: str
    prefill_pods: list[PodSpec] = field(default_factory=list)
    decode_pods: list[PodSpec] = field(default_factory=list)
    traffic_weight: float = 0.0

    @property
    def is_ready(self) -> bool:
        return len(self.prefill_pods) > 0 and len(self.decode_pods) > 0


@dataclass
class RolloutAuditRecord:
    request_id: str
    prefill_pod_id: str | None
    decode_pod_id: str | None
    prefill_revision: str | None
    decode_revision: str | None
    valid: bool
    reason: str


class RolloutScreener:
    """Audits every P/D routing decision and rejects any cross-revision v1 P <-> v2 D pairing."""

    def __init__(self) -> None:
        self.records: list[RolloutAuditRecord] = []

    @property
    def violations(self) -> list[RolloutAuditRecord]:
        return [r for r in self.records if not r.valid]

    def screen_decision(
        self,
        decision: ExtProcRouteDecision,
        pods_by_id: dict[str, PodSnapshot],
    ) -> RolloutAuditRecord:
        if decision.skip_prefill or not decision.prefill_pod_id or not decision.decode_pod_id:
            dec = pods_by_id.get(decision.decode_pod_id or "")
            rec = RolloutAuditRecord(
                request_id=decision.request_id,
                prefill_pod_id=decision.prefill_pod_id,
                decode_pod_id=decision.decode_pod_id,
                prefill_revision=None,
                decode_revision=dec.spec.model_revision if dec else None,
                valid=True,
                reason="single-pod or bypass route",
            )
            self.records.append(rec)
            return rec

        p_snap = pods_by_id.get(decision.prefill_pod_id)
        d_snap = pods_by_id.get(decision.decode_pod_id)
        p_rev = p_snap.spec.model_revision if p_snap else None
        d_rev = d_snap.spec.model_revision if d_snap else None
        valid = p_rev is not None and p_rev == d_rev
        rec = RolloutAuditRecord(
            request_id=decision.request_id,
            prefill_pod_id=decision.prefill_pod_id,
            decode_pod_id=decision.decode_pod_id,
            prefill_revision=p_rev,
            decode_revision=d_rev,
            valid=valid,
            reason="lockstep ok" if valid else f"VIOLATION: cross-revision {p_rev} P <-> {d_rev} D",
        )
        self.records.append(rec)
        return rec


class DisaggregatedSetController:
    """Manages atomic lockstep rollout across paired Prefill + Decode model revisions."""

    def __init__(self) -> None:
        self.revisions: dict[str, RevisionPair] = {}
        self.active_revision: str | None = None
        self.canary_revision: str | None = None
        self.screener = RolloutScreener()
        self._rr_counter = 0

    def register_pod(self, spec: PodSpec) -> None:
        pair = self.revisions.setdefault(spec.model_revision, RevisionPair(revision=spec.model_revision))
        if spec.role == PodRole.PREFILL and all(p.pod_id != spec.pod_id for p in pair.prefill_pods):
            pair.prefill_pods.append(spec)
        elif spec.role == PodRole.DECODE and all(p.pod_id != spec.pod_id for p in pair.decode_pods):
            pair.decode_pods.append(spec)
        if self.active_revision is None and pair.is_ready:
            self.active_revision = spec.model_revision
            pair.traffic_weight = 1.0

    def set_canary_weight(self, canary_revision: str, weight: float) -> bool:
        """Advance canary rollout only if BOTH Prefill and Decode pods for canary are ready."""
        pair = self.revisions.get(canary_revision)
        if pair is None or not pair.is_ready:
            return False
        clamped = max(0.0, min(1.0, weight))
        self.canary_revision = canary_revision
        pair.traffic_weight = clamped
        if self.active_revision and self.active_revision != canary_revision:
            self.revisions[self.active_revision].traffic_weight = round(1.0 - clamped, 4)
        if clamped >= 1.0:
            self.active_revision = canary_revision
            self.canary_revision = None
        return True

    def select_revision_for_request(self) -> str:
        """Smooth deterministic weighted traffic split across ready lockstep revision pairs."""
        self._rr_counter += 1
        if self.canary_revision and self.canary_revision in self.revisions:
            canary = self.revisions[self.canary_revision]
            if canary.is_ready and canary.traffic_weight > 0.0:
                w = canary.traffic_weight
                # Bresenham fractional accumulator: 0.5 weight -> alternating 1:1 split
                if int(self._rr_counter * w) > int((self._rr_counter - 1) * w):
                    return self.canary_revision
        if self.active_revision:
            return self.active_revision
        for rev, pair in self.revisions.items():
            if pair.is_ready:
                return rev
        raise RuntimeError("No ready DisaggregatedSet revision pair available")
