"""Pluggable worker backends (`sim` physics cluster simulator and `mlx` Apple Silicon)."""

from typing import Any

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
    ModelSpec,
    decode_step_ms,
    get_gpu_profile,
    kv_transfer_ms,
    prefill_ms,
    step_time_ms,
)
from llmd_lite.workers.kv_events import ZmqKVEventPublisher, ZmqKVEventSubscriber
from llmd_lite.workers.sim_engine import BlockManager, IterationEngine, SimWorkerEngine


def __getattr__(name: str) -> Any:
    # mlx-lm takes ~2 s to import; only pay for it when the MLX backend is actually used.
    if name in ("MLX_AVAILABLE", "MlxWorkerEngine"):
        from llmd_lite.workers import mlx_engine

        return getattr(mlx_engine, name)
    raise AttributeError(name)


__all__ = [
    "BlockManager",
    "GPU_PROFILES",
    "GpuProfile",
    "IterationEngine",
    "ModelSpec",
    "KVPullRequest",
    "KVPullResponse",
    "MLX_AVAILABLE",
    "MlxWorkerEngine",
    "SimWorkerEngine",
    "TokenChunk",
    "WorkerEngine",
    "ZmqKVEventPublisher",
    "ZmqKVEventSubscriber",
    "create_worker_app",
    "decode_step_ms",
    "format_prometheus_metrics",
    "get_gpu_profile",
    "kv_transfer_ms",
    "prefill_ms",
    "step_time_ms",
]
