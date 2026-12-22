"""Live Apple Silicon backend via `mlx-lm` (`--backend mlx`, optional extra `uv sync --extra mlx`).

What is real here: token generation on Metal, SSE streaming, prompt-KV reuse, KV events, and
a P->D handoff of real KV tensors between two local processes' worth of engines (serialized
with `save_prompt_cache`, i.e. "mlx_local" transport through the filesystem).

How prefix reuse works (see workers/prefix_store.py): prompts are tokenized with the model's
chat template + tokenizer (the same `PromptProcessor` the EPP uses), hashed into chained
blocks, and the longest cached block prefix is copied, trimmed to that length, and extended
by feeding only the remaining tokens to `mlx_lm.stream_generate` (as mlx_lm's own server
does). After generation the cache is trimmed back to the prompt's full blocks and stored, so
every published `BlockStored` block is servable.

P/D: phase 1 (prefill) feeds the prompt, samples the first token, saves the prompt KV and
returns `first_token_id`; phase 2 (decode) loads that KV, emits the first token, and feeds
*only* that token to continue — the prompt is never fed twice. Transfers whose KV namespace
(model@revision) differs from the decode worker's are refused (local prefill instead).

Concurrency (honest limits): one generation at a time per engine (batch size 1), run on a
dedicated worker thread so the event loop (metrics, /kv/snapshot, routing) stays responsive.
With batch size 1 there is no prefill/decode *interference* to remove, so live MLX P/D
demonstrates the plumbing and correctness of the handoff, not a TPOT benefit; the TPOT
benefit is studied in the simulator, where batching is modelled.
"""

from __future__ import annotations

import asyncio
import copy
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from llmd_lite import clock
from llmd_lite.protocol.hashing import (
    DEFAULT_BLOCK_SIZE,
    compute_chained_block_hashes,
    kv_namespace,
)
from llmd_lite.protocol.prompt import PromptProcessor
from llmd_lite.protocol.types import (
    CompletionRequest,
    KVSnapshot,
    KVTransferParams,
    PodMetrics,
    PodSpec,
    StorageTier,
)
from llmd_lite.workers.base import KVPullResponse, TokenChunk, WorkerEngine
from llmd_lite.workers.kv_events import ZmqKVEventPublisher
from llmd_lite.workers.prefix_store import CacheOps, PrefixKVStore

try:  # Optional Apple Silicon MLX imports
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.models.cache import (
        load_prompt_cache,
        make_prompt_cache,
        save_prompt_cache,
        trim_prompt_cache,
    )

    MLX_AVAILABLE = True
except ImportError:  # pragma: no cover - standard non-MLX dev/CI installs
    mx = None
    mlx_lm = None
    MLX_AVAILABLE = False


def _mlx_cache_ops() -> CacheOps:
    def num_tokens(cache: Any) -> int:
        return int(cache[0].offset) if cache else 0

    def trim_to(cache: Any, n: int) -> Any:
        excess = num_tokens(cache) - n
        if excess > 0:
            trim_prompt_cache(cache, excess)
        return cache

    return CacheOps(
        copy=copy.deepcopy,
        trim_to=trim_to,
        num_tokens=num_tokens,
        save=lambda p, c: save_prompt_cache(str(p), c),
        load=lambda p: load_prompt_cache(str(p)),
    )


class MlxWorkerEngine(WorkerEngine):
    """Live MLX WorkerEngine implementing the same contract as SimWorkerEngine."""

    def __init__(
        self,
        spec: PodSpec,
        *,
        model_id: str = "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        model_and_tokenizer: tuple[Any, Any] | None = None,
        gpu_capacity_tokens: int = 32_768,
        cpu_capacity_entries: int = 64,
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
        self.namespace = kv_namespace(spec.model_name, spec.model_revision)
        self._offload_dir = Path(disk_offload_dir or tempfile.mkdtemp(prefix=f"llmd-mlx-{spec.pod_id}-"))
        self._offload_dir.mkdir(parents=True, exist_ok=True)

        self.model, self.hf_tokenizer = model_and_tokenizer or mlx_lm.load(model_id)
        self.prompt_processor = PromptProcessor(self.hf_tokenizer, block_size=block_size)

        self.publisher = ZmqKVEventPublisher(spec.pod_id)
        if bind_zmq:
            self.spec.zmq_pub_endpoint = self.publisher.bind(zmq_bind_endpoint)
        self.store = PrefixKVStore(
            spec.pod_id,
            block_size=block_size,
            gpu_capacity_tokens=gpu_capacity_tokens,
            cpu_capacity_entries=cpu_capacity_entries,
            offload_dir=self._offload_dir,
            publisher=self.publisher,
            ops=_mlx_cache_ops(),
        )
        self._transfer_files: dict[str, Path] = {}
        # One thread owns the model, the caches and the store: MLX work never runs on the loop.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"mlx-{spec.pod_id}")
        self._http: httpx.AsyncClient | None = None

        self._counter_lock = threading.Lock()
        self._running_reqs = 0
        self._waiting_reqs = 0
        self._active_tokens = 0
        self._total_completed = 0
        self._ttft_history: deque[float] = deque(maxlen=100)
        self._tpot_history: deque[float] = deque(maxlen=100)
        self._hit_ratio_history: deque[float] = deque(maxlen=100)

    # ------------------------------------------------------------------ thread helpers

    async def _on_thread(self, fn: Callable[..., Any], *args: Any) -> Any:
        return await asyncio.wrap_future(self._executor.submit(fn, *args))

    def _hashes(self, token_ids: list[int]) -> list[str]:
        return compute_chained_block_hashes(token_ids, block_size=self.block_size, namespace=self.namespace)

    # ------------------------------------------------------------------ generation (worker thread)

    def generate_tokens(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        *,
        prefill_only: bool = False,
        transfer: KVTransferParams | None = None,
        transfer_path: str | None = None,
        use_cache: bool = True,
        emit: Callable[[str, int], None] | None = None,
    ) -> dict[str, Any]:
        """Synchronous generation; must run on the engine thread. Returns metadata."""
        hashes = self._hashes(prompt_ids)
        meta: dict[str, Any] = {"mode": "mlx_live"}
        out_ids: list[int] = []

        def _emit(text: str, tok: int) -> None:
            out_ids.append(tok)
            if emit is not None:
                emit(text, tok)

        cache: Any = None
        cached = 0
        first_from_prefill: tuple[str, int] | None = None
        if transfer is not None and transfer_path:
            meta["mode"] = "mlx_pd_decode"
            if transfer.kv_namespace and transfer.kv_namespace != self.namespace:
                meta["kv_namespace_mismatch"] = True  # never load KV from other weights
            else:
                cache = load_prompt_cache(transfer_path)
                cached = int(cache[0].offset)
                if cached != len(prompt_ids) or transfer.first_token_id is None:
                    cache, cached = None, 0  # inconsistent handoff: recompute locally
                else:
                    first_from_prefill = (transfer.first_token, int(transfer.first_token_id))
        if cache is None and use_cache:
            cache, cached = self.store.fetch(hashes, max_blocks=(len(prompt_ids) - 1) // self.block_size)
        if cache is None:
            cache, cached = make_prompt_cache(self.model), 0

        if first_from_prefill is not None:
            _emit(*first_from_prefill)
            feed = [first_from_prefill[1]]
            remaining = max_tokens - 1
            if transfer is not None and transfer.finished:
                remaining = 0
        else:
            feed = prompt_ids[cached:]
            remaining = 1 if prefill_only else max_tokens

        finish = "length"
        if remaining > 0:
            for resp in mlx_lm.stream_generate(
                self.model,
                self.hf_tokenizer,
                prompt=mx.array(feed),
                max_tokens=remaining,
                prompt_cache=cache,
            ):
                _emit(resp.text, int(resp.token))
                if resp.finish_reason is not None:
                    finish = resp.finish_reason
                    break

        if prefill_only:
            # Cache now holds KV for exactly the prompt (the sampled token is not fed).
            transfer_id = f"kvx-{uuid.uuid4().hex[:12]}"
            path = self._offload_dir / f"transfer-{transfer_id}.safetensors"
            save_prompt_cache(str(path), cache)
            self._transfer_files[transfer_id] = path
            meta.update(
                mode="mlx_pd_prefill",
                transfer_id=transfer_id,
                transfer_path=str(path),
                kv_bytes=path.stat().st_size,
            )
        n_full = len(prompt_ids) // self.block_size
        if use_cache and n_full > 0:
            excess = int(cache[0].offset) - n_full * self.block_size
            if excess > 0:
                trim_prompt_cache(cache, excess)
            self.store.insert(hashes[:n_full], cache)
        meta.update(cached_tokens=cached, finish_reason=finish, output_ids=out_ids)
        return meta

    async def generate_stream(self, req: CompletionRequest) -> AsyncIterator[TokenChunk]:
        loop = asyncio.get_running_loop()
        prompt_ids = self.prompt_processor.encode(req.prompt)
        prompt_tokens = max(1, len(prompt_ids))
        transfer_path: str | None = None
        params = req.kv_transfer_params if req.do_remote_prefill else None
        if params is not None:
            transfer_path = await self._resolve_transfer(params)

        queue: asyncio.Queue[tuple[str, int, float] | None] = asyncio.Queue()

        def emit(text: str, tok: int) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (text, tok, time.perf_counter()))

        submitted = time.perf_counter()
        with self._counter_lock:
            self._waiting_reqs += 1

        def job() -> dict[str, Any]:
            with self._counter_lock:
                self._waiting_reqs -= 1
                self._running_reqs += 1
                self._active_tokens += prompt_tokens
            try:
                return self.generate_tokens(
                    prompt_ids,
                    req.max_tokens,
                    prefill_only=req.do_remote_decode,
                    transfer=params,
                    transfer_path=transfer_path,
                    emit=emit,
                )
            finally:
                with self._counter_lock:
                    self._running_reqs -= 1
                    self._active_tokens -= prompt_tokens
                loop.call_soon_threadsafe(queue.put_nowait, None)

        fut = asyncio.wrap_future(self._executor.submit(job))
        items: list[tuple[str, int, float]] = []
        while True:
            item = await queue.get()
            if item is None:
                break
            items.append(item)
            # Hold back one token so the final chunk can carry is_final + metadata.
            if len(items) > 1:
                yield self._chunk(items, len(items) - 2, submitted, prompt_tokens, {}, None, False)
        meta = await fut
        cached = int(meta.get("cached_tokens", 0))
        hit_ratio = cached / prompt_tokens
        ttft = (items[0][2] - submitted) * 1000.0 if items else 0.0
        tpot = ((items[-1][2] - items[0][2]) * 1000.0 / (len(items) - 1)) if len(items) > 1 else 0.0
        self._ttft_history.append(ttft)
        if tpot:
            self._tpot_history.append(tpot)
        self._hit_ratio_history.append(hit_ratio)
        self._total_completed += 1
        kv_params = None
        if req.do_remote_decode and items:
            kv_params = KVTransferParams(
                transfer_id=meta["transfer_id"],
                prefill_pod_id=self.spec.pod_id,
                prefill_url=self.spec.url,
                block_hashes=self._hashes(prompt_ids),
                num_tokens=len(prompt_ids),
                kv_size_bytes=int(meta["kv_bytes"]),
                transport="mlx_local",
                prefill_ttft_ms=ttft,
                first_token=items[0][0],
                first_token_id=items[0][1],
                finished=meta.get("finish_reason") == "stop",
                payload_ref=meta["transfer_path"],
                kv_namespace=self.namespace,
            )
        public_meta = {k: v for k, v in meta.items() if k not in ("output_ids", "transfer_path")}
        if items:
            yield self._chunk(items, len(items) - 1, submitted, prompt_tokens, public_meta, kv_params, True, hit_ratio)

    def _chunk(
        self,
        items: list[tuple[str, int, float]],
        idx: int,
        submitted: float,
        prompt_tokens: int,
        meta: dict[str, Any],
        kv_params: KVTransferParams | None,
        final: bool,
        hit_ratio: float = 0.0,
    ) -> TokenChunk:
        text, tok, at = items[idx]
        ttft = (items[0][2] - submitted) * 1000.0
        tpot = ((at - items[0][2]) * 1000.0 / idx) if idx > 0 else 0.0
        return TokenChunk(
            text=text,
            token_index=idx,
            is_first=idx == 0,
            is_final=final,
            ttft_ms=ttft,
            tpot_ms=tpot,
            prompt_tokens=prompt_tokens,
            uncached_prompt_tokens=int(prompt_tokens * (1.0 - hit_ratio)),
            prefix_hit_ratio=hit_ratio,
            kv_transfer_params=kv_params,
            token_id=tok,
            metadata=meta,
        )

    async def _resolve_transfer(self, params: KVTransferParams) -> str | None:
        if params.payload_ref and Path(params.payload_ref).exists():
            return params.payload_ref
        if not params.prefill_url:
            return None
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=10.0)
        resp = await self._http.post(
            f"{params.prefill_url.rstrip('/')}/kv/transfer",
            json={"transfer_id": params.transfer_id, "decode_pod_id": self.spec.pod_id},
        )
        if resp.status_code == 200:
            path = resp.json().get("payload_ref")
            if path and Path(path).exists():
                return str(path)
        return None

    # ------------------------------------------------------------------ telemetry & admin

    def get_metrics(self) -> PodMetrics:
        return PodMetrics(
            num_requests_running=self._running_reqs,
            num_requests_waiting=self._waiting_reqs,
            gpu_cache_usage_perc=min(1.0, self.store.gpu_tokens / self.store.gpu_capacity_tokens),
            cpu_cache_usage_perc=min(1.0, len(self.store.cpu) / max(1, self.store.cpu_capacity_entries)),
            prefix_cache_hit_rate=float(np.mean(self._hit_ratio_history)) if self._hit_ratio_history else 0.0,
            active_tokens=self._active_tokens,
            kv_events_seq=self.publisher.seq,
            avg_ttft_ms=float(np.mean(self._ttft_history)) if self._ttft_history else 0.0,
            avg_tpot_ms=float(np.mean(self._tpot_history)) if self._tpot_history else 0.0,
            p90_ttft_ms=float(np.percentile(list(self._ttft_history), 90)) if self._ttft_history else 0.0,
            p90_tpot_ms=float(np.percentile(list(self._tpot_history), 90)) if self._tpot_history else 0.0,
            total_completed=self._total_completed,
            healthy=True,
            scraped_at=clock.now(),
        )

    def kv_snapshot(self) -> KVSnapshot:
        with self.publisher.lock:
            return KVSnapshot(
                pod_id=self.spec.pod_id,
                epoch=self.publisher.epoch,
                seq=self.publisher.seq,
                gpu_blocks=sorted(self.store.blocks(StorageTier.GPU)),
                cpu_blocks=sorted(self.store.blocks(StorageTier.CPU)),
            )

    def handle_kv_pull(self, block_hashes: list[str]) -> KVPullResponse:
        cpu = set(self.store.blocks(StorageTier.CPU))
        found = [h for h in block_hashes if h in cpu]
        return KVPullResponse(
            source_pod_id=self.spec.pod_id,
            found_blocks=found,
            tier_by_block={h: StorageTier.CPU.value for h in found},
            transfer_bytes=0,
        )

    def fetch_kv_transfer(self, transfer_id: str) -> dict[str, Any] | None:
        path = self._transfer_files.pop(transfer_id, None)
        if path is None or not path.exists():
            return None
        return {"transfer_id": transfer_id, "payload_ref": str(path)}

    def evict_gpu_blocks(self, count: int) -> list[str]:
        return self.store.evict_lru(count)

    def reset_cache(self) -> None:
        self.store.clear()

    async def akv_snapshot(self) -> KVSnapshot:
        return await self._on_thread(self.kv_snapshot)

    async def ahandle_kv_pull(self, block_hashes: list[str]) -> KVPullResponse:
        return await self._on_thread(self.handle_kv_pull, block_hashes)

    async def aevict_gpu_blocks(self, count: int) -> list[str]:
        return await self._on_thread(self.evict_gpu_blocks, count)

    async def areset_cache(self) -> None:
        await self._on_thread(self.reset_cache)

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        self.close()

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        self.publisher.close()
