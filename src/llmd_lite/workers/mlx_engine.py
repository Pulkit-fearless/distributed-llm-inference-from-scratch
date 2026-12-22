"""Live Apple Silicon Metal backend via `mlx-lm` (`--backend mlx`).

Optional dependency: install via `uv sync --extra mlx`.
Provides:
- Real token generation and real SSE streaming on Apple Silicon Metal (e.g. M4 Pro 48GB)
- Real prompt KV-cache reuse (in-memory GPU unified memory + CPU/disk `.safetensors` offload)
- Real ZMQ `KVEvents` (`BlockStored`, `BlockRemoved`, `AllBlocksCleared`)
- Real P -> D KV cache handoff between two local MLX workers via serialized KV cache files
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from llmd_lite.protocol.hashing import DEFAULT_BLOCK_SIZE, Tokenizer, compute_chained_block_hashes
from llmd_lite.protocol.types import (
    CompletionRequest,
    KVEvent,
    KVEventType,
    KVTransferParams,
    PodMetrics,
    PodSpec,
    StorageTier,
)
from llmd_lite.workers.base import KVPullResponse, TokenChunk, WorkerEngine
from llmd_lite.workers.kv_events import ZmqKVEventPublisher

try:  # Optional Apple Silicon MLX imports
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache

    MLX_AVAILABLE = True
except ImportError:  # pragma: no cover - standard non-MLX dev/CI installs
    mx = None
    mlx_lm = None
    make_prompt_cache = None
    save_prompt_cache = None
    load_prompt_cache = None
    MLX_AVAILABLE = False


class MlxWorkerEngine(WorkerEngine):
    """Live Apple Silicon MLX WorkerEngine implementing the exact same contract as SimWorkerEngine."""

    def __init__(
        self,
        spec: PodSpec,
        *,
        model_id: str = "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        gpu_capacity_entries: int = 16,
        disk_offload_dir: str | None = None,
        block_size: int = DEFAULT_BLOCK_SIZE,
        bind_zmq: bool = True,
        zmq_bind_endpoint: str = "tcp://127.0.0.1:0",
    ) -> None:
        if not MLX_AVAILABLE:
            raise RuntimeError(
                "mlx-lm is not installed. Install the optional Apple Silicon extra via "
                "`uv sync --extra mlx` to run `--backend mlx`."
            )

        self.spec = spec
        self.model_id = model_id
        self.block_size = block_size
        self.gpu_capacity_entries = max(1, gpu_capacity_entries)
        self._offload_dir = Path(
            disk_offload_dir or tempfile.mkdtemp(prefix=f"llmd-mlx-{spec.pod_id}-")
        )
        self._offload_dir.mkdir(parents=True, exist_ok=True)

        self.model, self.hf_tokenizer = mlx_lm.load(model_id)
        self.tokenizer = Tokenizer(self.hf_tokenizer)

        self.publisher = ZmqKVEventPublisher(spec.pod_id)
        if bind_zmq:
            self.spec.zmq_pub_endpoint = self.publisher.bind(zmq_bind_endpoint)

        # OrderedDict[prefix_key_hash -> (block_hashes, prompt_cache_obj)]
        self._gpu_prefix_caches: OrderedDict[str, tuple[list[str], Any]] = OrderedDict()
        self._disk_prefix_caches: OrderedDict[str, tuple[list[str], Path]] = OrderedDict()
        self._transfer_files: dict[str, Path] = {}

        self._lock = asyncio.Lock()
        self._running_reqs = 0
        self._waiting_reqs = 0
        self._active_tokens = 0
        self._total_completed = 0
        self._ttft_history: deque[float] = deque(maxlen=100)
        self._tpot_history: deque[float] = deque(maxlen=100)
        self._hit_ratio_history: deque[float] = deque(maxlen=100)

    def _evict_if_needed(self) -> None:
        while len(self._gpu_prefix_caches) > self.gpu_capacity_entries:
            victim_key, (victim_blocks, victim_cache) = self._gpu_prefix_caches.popitem(last=False)
            self.publisher.publish(
                KVEvent(
                    event_type=KVEventType.BLOCK_REMOVED,
                    pod_id=self.spec.pod_id,
                    block_hashes=victim_blocks,
                    tier=StorageTier.GPU,
                )
            )
            # Offload evicted prompt cache to local CPU/disk tier
            offload_path = self._offload_dir / f"{victim_key}.safetensors"
            save_prompt_cache(str(offload_path), victim_cache)
            self._disk_prefix_caches[victim_key] = (victim_blocks, offload_path)
            self.publisher.publish(
                KVEvent(
                    event_type=KVEventType.BLOCK_STORED,
                    pod_id=self.spec.pod_id,
                    block_hashes=victim_blocks,
                    tier=StorageTier.CPU,
                )
            )

    def _load_or_build_cache(self, block_hashes: list[str]) -> tuple[Any, float]:
        if not block_hashes:
            return make_prompt_cache(self.model), 0.0
        key = block_hashes[-1]
        if key in self._gpu_prefix_caches:
            self._gpu_prefix_caches.move_to_end(key)
            _, cached = self._gpu_prefix_caches[key]
            return cached, 1.0
        if key in self._disk_prefix_caches:
            blocks, path = self._disk_prefix_caches.pop(key)
            loaded = load_prompt_cache(str(path))
            self._gpu_prefix_caches[key] = (blocks, loaded)
            self.publisher.publish(
                KVEvent(
                    event_type=KVEventType.BLOCK_STORED,
                    pod_id=self.spec.pod_id,
                    block_hashes=blocks,
                    tier=StorageTier.GPU,
                )
            )
            self._evict_if_needed()
            return loaded, 1.0
        return make_prompt_cache(self.model), 0.0

    async def generate_stream(self, req: CompletionRequest) -> AsyncIterator[TokenChunk]:
        token_ids = self.tokenizer.encode(req.prompt)
        prompt_tokens = max(1, len(token_ids))
        block_hashes = compute_chained_block_hashes(token_ids, block_size=self.block_size)

        self._waiting_reqs += 1
        async with self._lock:
            self._waiting_reqs = max(0, self._waiting_reqs - 1)
            self._running_reqs += 1
            self._active_tokens += prompt_tokens
            t0 = time.perf_counter()

            try:
                # Phase 2 Decode: load real KV tensors serialized by local Prefill MLX worker
                prompt_cache: Any = None
                hit_ratio = 0.0
                if req.do_remote_prefill and req.kv_transfer_params is not None:
                    payload_ref = req.kv_transfer_params.payload_ref
                    if payload_ref and os.path.exists(payload_ref):
                        prompt_cache = load_prompt_cache(payload_ref)
                        hit_ratio = 1.0
                    elif req.kv_transfer_params.prefill_url:
                        async with httpx.AsyncClient(timeout=10.0) as client:
                            resp = await client.post(
                                f"{req.kv_transfer_params.prefill_url.rstrip('/')}/kv/transfer",
                                json={
                                    "transfer_id": req.kv_transfer_params.transfer_id,
                                    "decode_pod_id": self.spec.pod_id,
                                },
                            )
                            if resp.status_code == 200:
                                path = resp.json().get("payload_ref")
                                if path and os.path.exists(path):
                                    prompt_cache = load_prompt_cache(path)
                                    hit_ratio = 1.0

                if prompt_cache is None:
                    prompt_cache, hit_ratio = self._load_or_build_cache(block_hashes)

                # Phase 1 Prefill only: run 1 token step to populate prompt_cache, serialize, return
                if req.do_remote_decode:
                    first_tok = ""
                    for resp in mlx_lm.stream_generate(
                        self.model,
                        self.hf_tokenizer,
                        prompt=req.prompt,
                        max_tokens=1,
                        prompt_cache=prompt_cache,
                    ):
                        first_tok = resp.text
                        break
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                    transfer_id = f"kvx-{uuid.uuid4().hex[:12]}"
                    transfer_path = self._offload_dir / f"transfer-{transfer_id}.safetensors"
                    save_prompt_cache(str(transfer_path), prompt_cache)
                    self._transfer_files[transfer_id] = transfer_path
                    kv_bytes = transfer_path.stat().st_size

                    if block_hashes:
                        self._gpu_prefix_caches[block_hashes[-1]] = (block_hashes, prompt_cache)
                        self.publisher.publish(
                            KVEvent(
                                event_type=KVEventType.BLOCK_STORED,
                                pod_id=self.spec.pod_id,
                                block_hashes=block_hashes,
                                tier=StorageTier.GPU,
                            )
                        )
                        self._evict_if_needed()

                    params = KVTransferParams(
                        transfer_id=transfer_id,
                        prefill_pod_id=self.spec.pod_id,
                        prefill_url=self.spec.url,
                        block_hashes=block_hashes,
                        num_tokens=prompt_tokens,
                        kv_size_bytes=kv_bytes,
                        transport="mlx_local",
                        prefill_ttft_ms=ttft_ms,
                        first_token=first_tok,
                        payload_ref=str(transfer_path),
                    )
                    self._ttft_history.append(ttft_ms)
                    self._hit_ratio_history.append(hit_ratio)
                    self._total_completed += 1
                    yield TokenChunk(
                        text=first_tok,
                        token_index=0,
                        is_first=True,
                        is_final=True,
                        ttft_ms=ttft_ms,
                        tpot_ms=0.0,
                        prompt_tokens=prompt_tokens,
                        uncached_prompt_tokens=int(prompt_tokens * (1.0 - hit_ratio)),
                        prefix_hit_ratio=hit_ratio,
                        kv_transfer_params=params,
                        metadata={"mode": "mlx_pd_prefill"},
                    )
                    return

                # Standard or Phase 2 MLX token streaming
                ttft_ms = 0.0
                last_ts = t0
                tpot_samples: list[float] = []
                for idx, resp in enumerate(
                    mlx_lm.stream_generate(
                        self.model,
                        self.hf_tokenizer,
                        prompt=req.prompt,
                        max_tokens=req.max_tokens,
                        prompt_cache=prompt_cache,
                    )
                ):
                    now = time.perf_counter()
                    if idx == 0:
                        ttft_ms = (now - t0) * 1000.0
                    else:
                        tpot_samples.append((now - last_ts) * 1000.0)
                    last_ts = now
                    is_final = idx == req.max_tokens - 1 or resp.finish_reason is not None
                    yield TokenChunk(
                        text=resp.text,
                        token_index=idx,
                        is_first=(idx == 0),
                        is_final=is_final,
                        ttft_ms=ttft_ms,
                        tpot_ms=float(np.mean(tpot_samples)) if tpot_samples else 0.0,
                        prompt_tokens=prompt_tokens,
                        uncached_prompt_tokens=int(prompt_tokens * (1.0 - hit_ratio)),
                        prefix_hit_ratio=hit_ratio,
                        metadata={"mode": "mlx_live"},
                    )
                    await asyncio.sleep(0)

                if block_hashes:
                    self._gpu_prefix_caches[block_hashes[-1]] = (block_hashes, prompt_cache)
                    self.publisher.publish(
                        KVEvent(
                            event_type=KVEventType.BLOCK_STORED,
                            pod_id=self.spec.pod_id,
                            block_hashes=block_hashes,
                            tier=StorageTier.GPU,
                        )
                    )
                    self._evict_if_needed()

                self._ttft_history.append(ttft_ms)
                if tpot_samples:
                    self._tpot_history.append(float(np.mean(tpot_samples)))
                self._hit_ratio_history.append(hit_ratio)
                self._total_completed += 1
            finally:
                self._running_reqs = max(0, self._running_reqs - 1)
                self._active_tokens = max(0, self._active_tokens - prompt_tokens)

    def get_metrics(self) -> PodMetrics:
        return PodMetrics(
            num_requests_running=self._running_reqs,
            num_requests_waiting=self._waiting_reqs,
            gpu_cache_usage_perc=min(
                1.0, len(self._gpu_prefix_caches) / self.gpu_capacity_entries
            ),
            cpu_cache_usage_perc=min(
                1.0, len(self._disk_prefix_caches) / max(1, self.gpu_capacity_entries * 4)
            ),
            prefix_cache_hit_rate=(
                float(np.mean(self._hit_ratio_history)) if self._hit_ratio_history else 0.0
            ),
            active_tokens=self._active_tokens,
            avg_ttft_ms=float(np.mean(self._ttft_history)) if self._ttft_history else 0.0,
            avg_tpot_ms=float(np.mean(self._tpot_history)) if self._tpot_history else 0.0,
            p90_ttft_ms=(
                float(np.percentile(list(self._ttft_history), 90)) if self._ttft_history else 0.0
            ),
            p90_tpot_ms=(
                float(np.percentile(list(self._tpot_history), 90)) if self._tpot_history else 0.0
            ),
            total_completed=self._total_completed,
            healthy=True,
            scraped_at=time.time(),
        )

    def handle_kv_pull(self, block_hashes: list[str]) -> KVPullResponse:
        found: list[str] = []
        tiers: dict[str, str] = {}
        for _, (blocks, _) in self._gpu_prefix_caches.items():
            for h in block_hashes:
                if h in blocks and h not in tiers:
                    found.append(h)
                    tiers[h] = StorageTier.GPU.value
        for _, (blocks, _) in self._disk_prefix_caches.items():
            for h in block_hashes:
                if h in blocks and h not in tiers:
                    found.append(h)
                    tiers[h] = StorageTier.CPU.value
        return KVPullResponse(
            source_pod_id=self.spec.pod_id,
            found_blocks=found,
            tier_by_block=tiers,
            transfer_bytes=len(found) * self.block_size * 32_768,
        )

    def fetch_kv_transfer(self, transfer_id: str) -> dict[str, Any] | None:
        path = self._transfer_files.pop(transfer_id, None)
        if path is None or not path.exists():
            return None
        return {"transfer_id": transfer_id, "payload_ref": str(path)}

    def evict_gpu_blocks(self, count: int) -> list[str]:
        evicted: list[str] = []
        for _ in range(min(count, len(self._gpu_prefix_caches))):
            _, (blocks, _) = self._gpu_prefix_caches.popitem(last=False)
            evicted.extend(blocks)
            self.publisher.publish(
                KVEvent(
                    event_type=KVEventType.BLOCK_REMOVED,
                    pod_id=self.spec.pod_id,
                    block_hashes=blocks,
                    tier=StorageTier.GPU,
                )
            )
        return evicted

    def reset_cache(self) -> None:
        self._gpu_prefix_caches.clear()
        self._disk_prefix_caches.clear()
        self.publisher.publish(
            KVEvent(
                event_type=KVEventType.ALL_BLOCKS_CLEARED,
                pod_id=self.spec.pod_id,
                tier=StorageTier.GPU,
            )
        )

    def close(self) -> None:
        self.publisher.close()
