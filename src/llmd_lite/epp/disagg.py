"""Milestone 5: P/D Disaggregation Profile Handler & Decider.

First principles:
In P/D disaggregation, why does `llm-d`'s `disagg-profile-handler` pick **Decode first**?
1. Decode holds the request for the entire autoregressive generation (tens to thousands of
   tokens), so Decode placement determines TPOT and long-lived KV occupancy.
2. Once the best Decode pod is selected, the **Decider** inspects whether that Decode pod
   *already* caches enough of the prompt's prefix blocks (or whether the uncached prompt is
   so short that paying P -> D KV transfer latency costs more than local prefill on D).
   - If YES (`skip_prefill=True`): bypass Prefill entirely! Send straight to D.
   - If NO (`skip_prefill=False`): pick the best Prefill pod whose `model_revision` strictly
     matches the chosen Decode pod (Milestone 6 Lockstep Rollout invariant — never pair v1 P
     with v2 D!), and attach `x-prefiller-host-port` so the Decode Routing Sidecar executes
     the 2-phase `P (do_remote_decode=True, max_tokens=1) -> KVTransferParams -> D` handoff.
"""

from __future__ import annotations

from dataclasses import dataclass

from llmd_lite.epp.kv_index import KVIndexBase
from llmd_lite.epp.scorers import (
    RevisionLockstepFilter,
    RoleFilter,
    SchedulerPipeline,
)
from llmd_lite.protocol.hashing import estimate_tokens
from llmd_lite.protocol.types import (
    HEADER_DECODE_POD,
    HEADER_PREFILL_POD,
    HEADER_PREFILLER_HOST_PORT,
    ExtProcRequestArrival,
    ExtProcRouteDecision,
    PodRole,
    PodSnapshot,
    RouteAction,
    RoutingMode,
)


@dataclass
class DisaggDeciderConfig:
    # Skip remote prefill when Decode already caches >= this fraction of the prompt
    cached_prefix_bypass_ratio: float = 0.70
    # Skip remote prefill when uncached tokens are below this crossover threshold
    # (transfer RTT > prefill compute savings for tiny prompts!)
    min_uncached_tokens_rdma: int = 128
    min_uncached_tokens_tcp: int = 512


class DisaggDecider:
    """Decides whether remote P -> D disaggregation beats direct local execution on Decode."""

    def __init__(self, config: DisaggDeciderConfig | None = None) -> None:
        self.config = config or DisaggDeciderConfig()

    def should_disaggregate(
        self,
        *,
        prompt_tokens: int,
        decode_prefix_hit_ratio: float,
        transport: str = "rdma",
    ) -> tuple[bool, str]:
        if decode_prefix_hit_ratio >= self.config.cached_prefix_bypass_ratio:
            return (
                False,
                f"skip_prefill: decode already caches {decode_prefix_hit_ratio:.0%} of prefix",
            )
        uncached = max(1, int(prompt_tokens * (1.0 - decode_prefix_hit_ratio)))
        threshold = (
            self.config.min_uncached_tokens_rdma
            if transport in ("rdma", "mlx_local")
            else self.config.min_uncached_tokens_tcp
        )
        if uncached < threshold:
            return (
                False,
                f"skip_prefill: {uncached} uncached tokens < {threshold} ({transport} crossover)",
            )
        return (
            True,
            f"disagg: {uncached} uncached tokens >= {threshold} ({transport})",
        )


class DisaggProfileHandler:
    """Orchestrates Pick-Decode-First -> Decider -> Lockstep-Filtered Pick-Prefill."""

    def __init__(
        self,
        *,
        decode_pipeline: SchedulerPipeline,
        prefill_pipeline: SchedulerPipeline,
        kv_index: KVIndexBase,
        decider: DisaggDecider | None = None,
    ) -> None:
        self.decode_pipeline = decode_pipeline
        self.prefill_pipeline = prefill_pipeline
        self.kv_index = kv_index
        self.decider = decider or DisaggDecider()

    def route(
        self,
        request: ExtProcRequestArrival,
        pods: list[PodSnapshot],
        *,
        queue_wait_ms: float = 0.0,
    ) -> ExtProcRouteDecision:
        # 1. Pick Decode pod FIRST
        decode_res = self.decode_pipeline.schedule(
            pods,
            request,
            extra_filters=[RoleFilter({PodRole.DECODE}), RevisionLockstepFilter()],
        )
        if decode_res is None:
            return ExtProcRouteDecision(
                request_id=request.request_id,
                action=RouteAction.SHED,
                mode=RoutingMode.PD_DISAGG,
                reason="no healthy decode pods available for revision",
                http_status=503,
            )

        decode_pod = decode_res.pod
        decode_match = decode_res.context.prefix_matches.get(
            decode_pod.pod_id
        ) or self.kv_index.match_prompt(decode_pod.pod_id, request.prompt)
        prompt_tokens = max(1, estimate_tokens(request.prompt))

        # 2. Evaluate Decider: can we skip Prefill?
        use_remote_prefill, reason = self.decider.should_disaggregate(
            prompt_tokens=prompt_tokens,
            decode_prefix_hit_ratio=decode_match.hit_ratio,
            transport=decode_pod.spec.transport,
        )

        # Target URL for Proxy is the Decode Routing Sidecar if configured, else Decode worker directly
        decode_ingress = decode_pod.spec.sidecar_url or decode_pod.spec.url

        if not use_remote_prefill:
            pred = decode_res.context.predictions.get(decode_pod.pod_id)
            return ExtProcRouteDecision(
                request_id=request.request_id,
                action=RouteAction.ROUTE,
                mode=RoutingMode.PD_DISAGG,
                target_url=decode_ingress,
                selected_pod_id=decode_pod.pod_id,
                decode_pod_id=decode_pod.pod_id,
                decode_url=decode_pod.spec.url,
                skip_prefill=True,
                routing_headers={HEADER_DECODE_POD: decode_pod.pod_id},
                queue_wait_ms=queue_wait_ms,
                score_breakdown=decode_res.total_scores,
                predicted_ttft_ms=pred.ttft_ms if pred else None,
                predicted_tpot_ms=pred.tpot_ms if pred else None,
                prefix_hit_ratio=decode_match.hit_ratio,
                reason=reason,
            )

        # 3. Pick Prefill pod with STRICT RevisionLockstepFilter matching Decode's revision!
        lockstep_filter = RevisionLockstepFilter(required_revision=decode_pod.spec.model_revision)
        prefill_res = self.prefill_pipeline.schedule(
            pods,
            request,
            extra_filters=[RoleFilter({PodRole.PREFILL}), lockstep_filter],
        )
        if prefill_res is None:
            return ExtProcRouteDecision(
                request_id=request.request_id,
                action=RouteAction.SHED,
                mode=RoutingMode.PD_DISAGG,
                reason=(
                    f"lockstep blocked: no prefill pod matching decode revision "
                    f"'{decode_pod.spec.model_revision}'"
                ),
                http_status=503,
            )

        prefill_pod = prefill_res.pod
        prefill_match = prefill_res.context.prefix_matches.get(
            prefill_pod.pod_id
        ) or self.kv_index.match_prompt(prefill_pod.pod_id, request.prompt)

        p_pred = prefill_res.context.predictions.get(prefill_pod.pod_id)
        d_pred = decode_res.context.predictions.get(decode_pod.pod_id)

        return ExtProcRouteDecision(
            request_id=request.request_id,
            action=RouteAction.ROUTE,
            mode=RoutingMode.PD_DISAGG,
            target_url=decode_ingress,
            selected_pod_id=decode_pod.pod_id,
            prefill_pod_id=prefill_pod.pod_id,
            prefill_url=prefill_pod.spec.url,
            decode_pod_id=decode_pod.pod_id,
            decode_url=decode_pod.spec.url,
            skip_prefill=False,
            routing_headers={
                HEADER_PREFILLER_HOST_PORT: prefill_pod.spec.url,
                HEADER_PREFILL_POD: prefill_pod.pod_id,
                HEADER_DECODE_POD: decode_pod.pod_id,
            },
            queue_wait_ms=queue_wait_ms,
            score_breakdown=prefill_res.total_scores,
            predicted_ttft_ms=p_pred.ttft_ms if p_pred else None,
            predicted_tpot_ms=d_pred.tpot_ms if d_pred else None,
            prefix_hit_ratio=prefill_match.hit_ratio,
            reason=f"{reason}; lockstep_rev={decode_pod.spec.model_revision}",
        )
