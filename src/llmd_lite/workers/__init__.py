"""Pluggable worker backends (`sim` physics cluster simulator and `mlx` Apple Silicon)."""

from llmd_lite.workers.base import (
    KVPullRequest,
    KVPullResponse,
    TokenChunk,
    WorkerEngine,
    create_worker_app,
    format_prometheus_metrics,
)
from llmd_lite.workers.gpu_profiles import (
    GPU_PROFILES,
    GpuProfile,
    compute_decode_tpot_ms,
    compute_kv_transfer_ms,
    compute_prefill_ms,
    get_gpu_profile,
)
from llmd_lite.workers.kv_events import ZmqKVEventPublisher, ZmqKVEventSubscriber
from llmd_lite.workers.mlx_engine import MLX_AVAILABLE, MlxWorkerEngine
from llmd_lite.workers.sim_engine import SimWorkerEngine, TieredBlockCache

__all__ = [
    "GPU_PROFILES",
    "GpuProfile",
    "KVPullRequest",
    "KVPullResponse",
    "MLX_AVAILABLE",
    "MlxWorkerEngine",
    "SimWorkerEngine",
    "TieredBlockCache",
    "TokenChunk",
    "WorkerEngine",
    "ZmqKVEventPublisher",
    "ZmqKVEventSubscriber",
    "compute_decode_tpot_ms",
    "compute_kv_transfer_ms",
    "compute_prefill_ms",
    "create_worker_app",
    "format_prometheus_metrics",
    "get_gpu_profile",
]
