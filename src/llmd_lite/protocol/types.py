"""Wire schemas and domain models shared by Proxy, EPP, Workers, Sidecar, and Ops."""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from llmd_lite import clock

# Header names follow the current llm-d Router where an upstream equivalent exists
# (pkg/epp/metadata/consts.go, pkg/common/request/constants.go in llm-d/llm-d-router).
HEADER_OBJECTIVE = "x-llm-d-inference-objective"
HEADER_FAIRNESS_ID = "x-llm-d-inference-fairness-id"
HEADER_SLO_TTFT_MS = "x-llm-d-slo-ttft-ms"
HEADER_SLO_TPOT_MS = "x-llm-d-slo-tpot-ms"
# Upstream's session-ID affinity strategy reads `x-session-id` by default.
HEADER_SESSION_ID = "x-session-id"
# Selected rollout revision; router-owned (set by the rollout controller, never by clients).
HEADER_MODEL_REVISION = "x-llm-d-disagg-revision"
HEADER_REQUEST_ID = "x-request-id"
HEADER_PREFILLER_HOST_PORT = "x-llm-d-prefiller-host-port"
HEADER_FLOW_QUEUE_DURATION_MS = "x-llm-d-flow-queue-duration-ms"
# Internal headers of this project (no upstream equivalent name).
HEADER_PREFILL_POD = "x-llm-d-prefill-pod"
HEADER_DECODE_POD = "x-llm-d-decode-pod"
HEADER_P2P_SOURCE_URL = "x-llm-d-p2p-source-url"
HEADER_P2P_SOURCE_POD = "x-llm-d-p2p-source-pod"

# Router-owned headers: untrusted clients must never set these past the L7 Proxy.
# Session id and per-request SLO headers stay client-controlled on purpose: session id is
# namespaced by the authenticated tenant at the proxy, and an SLO header only reorders the
# caller's *own* flow queue (EDF ordering is per flow), so neither can escalate priority.
TRUST_BOUNDARY_HEADERS: frozenset[str] = frozenset(
    {
        HEADER_OBJECTIVE,
        HEADER_FAIRNESS_ID,
        HEADER_MODEL_REVISION,
        HEADER_PREFILLER_HOST_PORT,
        HEADER_PREFILL_POD,
        HEADER_DECODE_POD,
        HEADER_P2P_SOURCE_URL,
        HEADER_P2P_SOURCE_POD,
        # Deprecated upstream aliases are stripped too so they can't be smuggled in.
        "x-gateway-inference-objective",
        "x-gateway-inference-fairness-id",
        "x-prefiller-host-port",
    }
)


class PodRole(StrEnum):
    MONOLITHIC = "monolithic"
    PREFILL = "prefill"
    DECODE = "decode"
    WIDE_EP = "wide_ep"


class GpuProfileName(StrEnum):
    H100_SXM = "h100_sxm"
    L40S = "l40s"
    A100_80G = "a100_80g"
    M4_PRO = "m4_pro"


class StorageTier(StrEnum):
    GPU = "gpu"
    CPU = "cpu"
    DISK = "disk"


class PriorityBand(StrEnum):
    CRITICAL = "critical"
    STANDARD = "standard"
    BATCH = "batch"

    @property
    def rank(self) -> int:
        # Lower rank = higher scheduling priority
        return {
            PriorityBand.CRITICAL: 0,
            PriorityBand.STANDARD: 1,
            PriorityBand.BATCH: 2,
        }[self]


OBJECTIVE_TO_PRIORITY: dict[str, PriorityBand] = {
    "critical": PriorityBand.CRITICAL,
    "realtime": PriorityBand.CRITICAL,
    "interactive": PriorityBand.STANDARD,
    "standard": PriorityBand.STANDARD,
    "batch": PriorityBand.BATCH,
    "sheddable": PriorityBand.BATCH,
}


class RouteAction(StrEnum):
    ROUTE = "route"
    SHED = "shed"


class RoutingMode(StrEnum):
    MONOLITHIC = "monolithic"
    PD_DISAGG = "pd_disagg"


class KVEventType(StrEnum):
    BLOCK_STORED = "BlockStored"
    BLOCK_REMOVED = "BlockRemoved"
    ALL_BLOCKS_CLEARED = "AllBlocksCleared"


class KVEvent(BaseModel):
    event_type: KVEventType
    pod_id: str
    block_hashes: list[str] = Field(default_factory=list)
    parent_block_hash: str | None = None
    tier: StorageTier = StorageTier.GPU
    seq: int = 0
    # Publisher incarnation: a new epoch means the worker restarted and seq restarted at 1.
    epoch: str = ""
    timestamp: float = Field(default_factory=clock.now)


class KVSnapshot(BaseModel):
    """Full resident-block state of one worker, consistent with event `seq` of `epoch`."""

    pod_id: str
    epoch: str
    seq: int
    gpu_blocks: list[str] = Field(default_factory=list)
    cpu_blocks: list[str] = Field(default_factory=list)


class KVTransferParams(BaseModel):
    """P -> D handoff descriptor returned by Phase 1 Prefill and consumed by Phase 2 Decode."""

    transfer_id: str = Field(default_factory=lambda: f"kvx-{uuid.uuid4().hex[:12]}")
    prefill_pod_id: str
    prefill_url: str
    decode_pod_id: str | None = None
    block_hashes: list[str] = Field(default_factory=list)
    num_tokens: int = 0
    kv_size_bytes: int = 0
    transport: str = "rdma"  # "rdma" | "tcp" | "mlx_local"
    prefill_ttft_ms: float = 0.0
    first_token: str = ""
    # Token id sampled by prefill; decode emits it first and feeds it as its first input.
    first_token_id: int | None = None
    finished: bool = False  # prefill already hit EOS
    # KV namespace (model@revision) the tensors were computed with; decode refuses a mismatch.
    kv_namespace: str = ""
    payload_ref: str | None = None  # optional serialized tensor handle for live MLX P->D


class DpRankState(BaseModel):
    """Per-data-parallel-rank load of a wide-EP pod (DP attention ranks).

    Only load is tracked: in wide-EP every token is dispatched to experts on all EP ranks by
    the router *inside* each MoE layer, so a request has no meaningful "expert affinity".
    """

    dp_rank: int
    active_requests: int = 0
    waiting_requests: int = 0
    kv_cache_usage: float = 0.0


class PodSpec(BaseModel):
    pod_id: str
    url: str
    role: PodRole = PodRole.MONOLITHIC
    gpu_profile: GpuProfileName = GpuProfileName.H100_SXM
    tp_size: int = 1
    model_name: str = "Qwen2.5-1.5B-Instruct"
    model_revision: str = "v1"
    zmq_pub_endpoint: str | None = None
    sidecar_url: str | None = None  # Decode pod routing sidecar ingress
    transport: str = "rdma"
    dp_size: int = 1
    ep_size: int = 1
    metadata: dict[str, Any] = Field(default_factory=dict)


class PodMetrics(BaseModel):
    num_requests_running: int = 0
    num_requests_waiting: int = 0
    gpu_cache_usage_perc: float = 0.0
    cpu_cache_usage_perc: float = 0.0
    prefix_cache_hit_rate: float = 0.0
    active_tokens: int = 0
    kv_events_seq: int = 0
    avg_ttft_ms: float = 0.0
    avg_tpot_ms: float = 0.0
    p90_ttft_ms: float = 0.0
    p90_tpot_ms: float = 0.0
    total_completed: int = 0
    healthy: bool = True
    dp_ranks: list[DpRankState] = Field(default_factory=list)
    scraped_at: float = Field(default_factory=clock.now)


class PodSnapshot(BaseModel):
    spec: PodSpec
    metrics: PodMetrics = Field(default_factory=PodMetrics)
    # Requests the EPP dispatched to this pod and has not seen complete (from its leases).
    in_flight: int = 0

    @property
    def pod_id(self) -> str:
        return self.spec.pod_id

    @property
    def kv_namespace(self) -> str:
        from llmd_lite.protocol.hashing import kv_namespace

        return kv_namespace(self.spec.model_name, self.spec.model_revision)

    @property
    def queue_depth(self) -> int:
        return self.metrics.num_requests_running + self.metrics.num_requests_waiting

    @property
    def inflight_credit(self) -> int:
        """Dispatched requests the last scrape doesn't reflect yet (llm-d inflight-load-producer):
        `max(0, in_flight - (waiting + running))`."""
        return max(0, self.in_flight - self.queue_depth)

    @property
    def effective_waiting(self) -> int:
        return self.metrics.num_requests_waiting + self.inflight_credit

    def metrics_age_s(self, now: float) -> float:
        return max(0.0, now - self.metrics.scraped_at)


# --- OpenAI-compatible inference payloads ---


class ChatMessage(BaseModel):
    role: str
    content: str


class CompletionRequest(BaseModel):
    model: str = "Qwen2.5-1.5B-Instruct"
    prompt: str
    max_tokens: int = 64
    temperature: float = 0.0
    stream: bool = False
    # P/D disaggregation & P2P extensions
    do_remote_decode: bool = False
    do_remote_prefill: bool = False
    kv_transfer_params: KVTransferParams | None = None
    p2p_source_url: str | None = None
    p2p_block_hashes: list[str] = Field(default_factory=list)
    dp_rank_hint: int | None = None
    request_id: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str = "Qwen2.5-1.5B-Instruct"
    messages: list[ChatMessage]
    max_tokens: int = 64
    temperature: float = 0.0
    stream: bool = False
    do_remote_decode: bool = False
    do_remote_prefill: bool = False
    kv_transfer_params: KVTransferParams | None = None
    p2p_source_url: str | None = None
    p2p_block_hashes: list[str] = Field(default_factory=list)
    dp_rank_hint: int | None = None
    request_id: str | None = None


# --- Proxy <-> EPP RPC contract ---
# Inspired by Envoy ext_proc, but NOT ext_proc: real ext_proc is one bidirectional gRPC stream
# per request whose lifetime equals the request's, so the EPP learns about completion (or a
# dropped client) for free. Here arrival and completion are two independent HTTP calls, which
# is why the EPP holds admission *leases* with a TTL (see epp/flow_control.py).


class ExtProcRequestArrival(BaseModel):
    request_id: str = Field(default_factory=lambda: f"req-{uuid.uuid4().hex[:12]}")
    model: str = "Qwen2.5-1.5B-Instruct"
    # Exactly one of `prompt` (/v1/completions) or `messages` (/v1/chat/completions). The EPP
    # renders + tokenizes once with the model's tokenizer (protocol/prompt.py).
    prompt: str = ""
    messages: list[ChatMessage] | None = None
    max_tokens: int = 64
    objective: str = "standard"
    fairness_id: str = "default"
    session_id: str | None = None
    model_revision: str | None = None
    target_slo_ttft_ms: float | None = None
    target_slo_tpot_ms: float | None = None


class ExtProcRouteDecision(BaseModel):
    request_id: str
    action: RouteAction = RouteAction.ROUTE
    mode: RoutingMode = RoutingMode.MONOLITHIC
    target_url: str | None = None
    selected_pod_id: str | None = None
    prefill_pod_id: str | None = None
    prefill_url: str | None = None
    decode_pod_id: str | None = None
    decode_url: str | None = None
    skip_prefill: bool = False
    p2p_source_pod_id: str | None = None
    p2p_source_url: str | None = None
    p2p_block_hashes: list[str] = Field(default_factory=list)
    dp_rank_hint: int | None = None
    routing_headers: dict[str, str] = Field(default_factory=dict)
    queue_wait_ms: float = 0.0
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    predicted_ttft_ms: float | None = None
    predicted_tpot_ms: float | None = None
    prefix_hit_ratio: float = 0.0
    reason: str = ""
    http_status: int = 200
    # Lease the proxy must release on completion; the EPP reaps it after `lease_ttl_s`.
    lease_ttl_s: float = 0.0


class ExtProcResponseComplete(BaseModel):
    request_id: str
    pod_id: str
    prefill_pod_id: str | None = None
    prompt_tokens: int = 0
    output_tokens: int = 0
    uncached_prompt_tokens: int = 0
    prefix_hit_ratio: float = 0.0
    # Proxy-measured, client-perceived timings (wall clock at the proxy):
    # e2e_ttft = arrival -> first token (includes EPP queue wait, P/D phase 1 + KV transfer);
    # dispatch_ttft = routing decision -> first token (the part the chosen pod is responsible for).
    e2e_ttft_ms: float = 0.0
    dispatch_ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    total_latency_ms: float = 0.0
    status_code: int = 200
    error: str | None = None


# --- Milestone 6: OpenAI-compatible /v1/batches ---


class BatchStatus(StrEnum):
    VALIDATING = "validating"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class BatchItem(BaseModel):
    custom_id: str
    prompt: str
    max_tokens: int = 64
    model: str = "Qwen2.5-1.5B-Instruct"


class BatchCreateRequest(BaseModel):
    items: list[BatchItem]
    fairness_id: str = "batch-default"
    completion_window: str = "24h"
    metadata: dict[str, str] = Field(default_factory=dict)


class BatchJob(BaseModel):
    id: str = Field(default_factory=lambda: f"batch_{uuid.uuid4().hex[:12]}")
    object: str = "batch"
    status: BatchStatus = BatchStatus.VALIDATING
    created_at: float = Field(default_factory=time.time)
    completed_at: float | None = None
    total_requests: int = 0
    completed_requests: int = 0
    failed_requests: int = 0
    fairness_id: str = "batch-default"
    results: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)
