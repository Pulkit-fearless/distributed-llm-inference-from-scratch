"""P/D disaggregation: decode-first profile handler + prefix-based P/D decider.

Mirrors llm-d Router's `disagg-profile-handler` (decode stage always, prefill stage only if
the prefill decider approves) and `prefix-based-pd-decider`:

1. Pick the Decode pod FIRST: decode holds the request (and its KV) for the whole generation,
   so its placement dominates TPOT and memory occupancy.
2. Decider: disaggregate only if the prompt suffix NOT already cached on that decode pod is at
   least `non_cached_tokens` long. Below that, the fixed cost of a second hop + KV transfer
   exceeds the prefill work saved, so the decode pod prefills locally ("skip prefill").
   (Upstream: one `nonCachedTokens` threshold. Extension here: the threshold may depend on
   the KV transport, since a TCP transfer has a much higher crossover than RDMA.)
3. Pick the Prefill pod with a strict revision filter equal to the decode pod's revision
   (lockstep: never pair v1 prefill KV with a v2 decode pod), and tell the decode sidecar
   where it is via `x-llm-d-prefiller-host-port`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from llmd_lite.epp.kv_index import KVIndexBase
from llmd_lite.epp.scorers import (
    PodFilter,
    RevisionLockstepFilter,
    RoleFilter,
    SchedulerPipeline,
    SchedulingContext,
)
from llmd_lite.protocol.types import (
    HEADER_DECODE_POD,
    HEADER_PREFILL_POD,
    HEADER_PREFILLER_HOST_PORT,
    ExtProcRouteDecision,
    PodRole,
    PodSnapshot,
    RouteAction,
    RoutingMode,
)


@dataclass
class DisaggDeciderConfig:
    non_cached_tokens: int = 128
    # Optional per-transport override (project extension; upstream has a single threshold).
    non_cached_tokens_by_transport: dict[str, int] = field(
        default_factory=lambda: {"rdma": 128, "mlx_local": 128, "tcp": 512}
    )
    min_prompt_tokens: int = 0


class DisaggDecider:
    """Decides whether remote prefill beats prefilling locally on the chosen decode pod."""

    def __init__(self, config: DisaggDeciderConfig | None = None) -> None:
        self.config = config or DisaggDeciderConfig()

    def threshold(self, transport: str) -> int:
        return self.config.non_cached_tokens_by_transport.get(transport, self.config.non_cached_tokens)

    def should_disaggregate(
        self,
        *,
        prompt_tokens: int,
        decode_cached_tokens: int,
        transport: str = "rdma",
    ) -> tuple[bool, str]:
        threshold = self.threshold(transport)
        if threshold <= 0:
            return False, "skip_prefill: decider disabled (threshold 0)"
        if prompt_tokens < self.config.min_prompt_tokens:
            return False, f"skip_prefill: prompt {prompt_tokens} < {self.config.min_prompt_tokens}"
        uncached = max(0, prompt_tokens - decode_cached_tokens)
        if uncached < threshold:
            return False, f"skip_prefill: {uncached} uncached tokens < {threshold} ({transport})"
        return True, f"disagg: {uncached} uncached tokens >= {threshold} ({transport})"


class DisaggProfileHandler:
    """Orchestrates Pick-Decode-First -> Decider -> Lockstep-Filtered Pick-Prefill."""

    def __init__(
        self,
        *,
        decode_pipeline: SchedulerPipeline,
        prefill_pipeline: SchedulerPipeline,
        kv_index: KVIndexBase,
        decider: DisaggDecider | None = None,
        enforce_lockstep: bool = True,  # False only for the experiments/08 ablation
    ) -> None:
        self.enforce_lockstep = enforce_lockstep
        self.decode_pipeline = decode_pipeline
        self.prefill_pipeline = prefill_pipeline
        self.kv_index = kv_index
        self.decider = decider or DisaggDecider()

    def route(
        self,
        ctx: SchedulingContext,
        pods: list[PodSnapshot],
        *,
        queue_wait_ms: float = 0.0,
    ) -> ExtProcRouteDecision:
        request = ctx.request
        # 1. Pick Decode pod FIRST
        decode_res = self.decode_pipeline.schedule(
            pods,
            ctx,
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
        decode_match = ctx.match(self.kv_index, decode_pod)
        # Speculative entries are a routing hint, not KV the decode pod can actually reuse.
        cached_blocks = decode_match.matched_blocks - decode_match.speculative_matched

        # 2. Evaluate Decider: can we skip Prefill?
        use_remote_prefill, reason = self.decider.should_disaggregate(
            prompt_tokens=ctx.prompt_tokens,
            decode_cached_tokens=cached_blocks * ctx.prompt.block_size,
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
        prefill_filters: list[PodFilter] = [RoleFilter({PodRole.PREFILL})]
        if self.enforce_lockstep:
            prefill_filters.append(RevisionLockstepFilter(required_revision=decode_pod.spec.model_revision))
        prefill_res = self.prefill_pipeline.schedule(pods, ctx, extra_filters=prefill_filters)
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
        prefill_match = ctx.match(self.kv_index, prefill_pod)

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
