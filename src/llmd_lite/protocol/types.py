"""Wire schemas and domain models shared by Proxy, EPP, Workers, Sidecar, and Ops."""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

# Trust-boundary and internal routing headers (matching llm-d conventions)
HEADER_OBJECTIVE = "x-llm-d-inference-objective"
HEADER_FAIRNESS_ID = "x-llm-d-inference-fairness-id"
HEADER_SESSION_ID = "x-llm-d-session-id"
HEADER_MODEL_REVISION = "x-llm-d-model-revision"
HEADER_REQUEST_ID = "x-request-id"
HEADER_PREFILLER_HOST_PORT = "x-prefiller-host-port"
HEADER_PREFILL_POD = "x-llm-d-prefill-pod"
HEADER_DECODE_POD = "x-llm-d-decode-pod"
HEADER_P2P_SOURCE_URL = "x-llm-d-p2p-source-url"
HEADER_P2P_SOURCE_POD = "x-llm-d-p2p-source-pod"

# Untrusted clients must never spoof these headers past the L7 Proxy.
TRUST_BOUNDARY_HEADERS: frozenset[str] = frozenset(
    {
        HEADER_OBJECTIVE,
        HEADER_FAIRNESS_ID,
        HEADER_PREFILLER_HOST_PORT,
        HEADER_PREFILL_POD,
        HEADER_DECODE_POD,
        HEADER_P2P_SOURCE_URL,
        HEADER_P2P_SOURCE_POD,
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
    timestamp: float = Field(default_factory=time.time)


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
    payload_ref: str | None = None  # optional serialized tensor handle for live MLX P->D


class WideEpRankState(BaseModel):
    """Per-rank load metrics for Wide Expert Parallelism (DP attention + EP experts)."""

    dp_rank: int
    active_requests: int = 0
    kv_cache_usage: float = 0.0
    hot_experts: list[int] = Field(default_factory=list)
    expert_load: dict[int, float] = Field(default_factory=dict)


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
    avg_ttft_ms: float = 0.0
    avg_tpot_ms: float = 0.0
    p90_ttft_ms: float = 0.0
    p90_tpot_ms: float = 0.0
    total_completed: int = 0
    healthy: bool = True
    wide_ep_ranks: list[WideEpRankState] = Field(default_factory=list)
    scraped_at: float = Field(default_factory=time.time)


class PodSnapshot(BaseModel):
    spec: PodSpec
    metrics: PodMetrics = Field(default_factory=PodMetrics)

    @property
    def pod_id(self) -> str:
        return self.spec.pod_id

    @property
    def queue_depth(self) -> int:
        return self.metrics.num_requests_running + self.metrics.num_requests_waiting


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
    # Wide-EP routing hint (optional MoE expert affinity distribution)
    target_experts: list[int] = Field(default_factory=list)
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
    target_experts: list[int] = Field(default_factory=list)
    dp_rank_hint: int | None = None
    request_id: str | None = None

    def render_prompt(self) -> str:
        parts = [f"<|{m.role}|>\n{m.content}" for m in self.messages]
        parts.append("<|assistant|>\n")
        return "\n".join(parts)


# --- Proxy <-> EPP ext-proc RPC contract ---


class ExtProcRequestArrival(BaseModel):
    request_id: str = Field(default_factory=lambda: f"req-{uuid.uuid4().hex[:12]}")
    model: str = "Qwen2.5-1.5B-Instruct"
    prompt: str
    max_tokens: int = 64
    objective: str = "standard"
    fairness_id: str = "default"
    session_id: str | None = None
    model_revision: str | None = None
    target_slo_ttft_ms: float | None = None
    target_slo_tpot_ms: float | None = None
    target_experts: list[int] = Field(default_factory=list)
    arrival_ts: float = Field(default_factory=time.time)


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


class ExtProcResponseComplete(BaseModel):
    request_id: str
    pod_id: str
    prefill_pod_id: str | None = None
    prompt_tokens: int = 0
    output_tokens: int = 0
    uncached_prompt_tokens: int = 0
    prefix_hit_ratio: float = 0.0
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    total_latency_ms: float = 0.0
    status_code: int = 200
    error: str | None = None
    # Feature snapshot recorded at dispatch for online latency predictor training
    running_reqs_at_dispatch: int = 0
    waiting_reqs_at_dispatch: int = 0
    gpu_kv_util_at_dispatch: float = 0.0
    active_tokens_at_dispatch: int = 0
    gpu_profile: GpuProfileName = GpuProfileName.H100_SXM
    tp_size: int = 1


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
