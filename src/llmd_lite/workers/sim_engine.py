"""Iteration-level GPU serving simulator (`--backend sim`) behind the same worker contract as MLX.

What is modelled (first principles, vLLM-V1-like):
  * One step loop per pod (per DP rank). Every iteration schedules running sequences first
    (each decoding sequence contributes 1 token, partially prefilled prompts continue), then
    admits waiting sequences FCFS, all under a token budget (`max_batched_tokens`, i.e.
    chunked prefill) and `max_num_seqs`. The iteration takes `step_time_ms()` (roofline, see
    gpu_profiles.py) — so prefill/decode interference and batching effects emerge.
  * Paged KV memory with automatic prefix caching: full blocks are content-addressed by
    chained hashes; blocks with refcount 0 stay cached but are LRU-evictable (counted as
    free, like vLLM); evicted blocks are offloaded to a CPU tier; a CPU hit is reloaded over
    PCIe (bytes added to the step). When memory runs out a running sequence is preempted
    (recompute), newest first.
  * KV events (BlockStored/BlockRemoved per tier) are published in the exact order the state
    changed, with (epoch, seq), and `/kv/snapshot` returns state consistent with `seq`.
  * P/D: phase 1 runs the prompt with max_tokens=1 and returns the prompt's block hashes;
    phase 2 waits `kv_transfer_ms()` (bytes / link bandwidth), imports those blocks, and then
    decodes (re-computing only the partial trailing block). Transfers between different KV
    namespaces (model revisions) are refused and fall back to local prefill.
  * Optional P2P pull from a peer's CPU tier (project's take on llm-d's experimental P2P KV
    sharing): wait the transfer time, import the blocks, then schedule.

What is NOT modelled: real tensors/sampling (outputs are deterministic pseudo-words, one
tokenizer token each, so multi-turn prompts that include previous answers hit the cache),
CUDA graphs, speculative decoding, MoE all-to-all, network contention between transfers.

`time_scale` maps simulated ms to wall-clock sleeps (1.0 = real time). Engine-reported
latencies are always in *simulated* ms; anything measured outside (proxy) is wall-clock, so
only `time_scale=1.0` gives consistent units over HTTP. Quantitative experiments use the
discrete-event harness (llmd_lite/sim/des.py) where everything runs on one virtual clock.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np

from llmd_lite import clock
from llmd_lite.protocol.hashing import DEFAULT_BLOCK_SIZE, ChainedBlockHasher, kv_namespace
from llmd_lite.protocol.prompt import PromptProcessor
from llmd_lite.protocol.types import (
    CompletionRequest,
    DpRankState,
    KVEvent,
    KVEventType,
    KVSnapshot,
    KVTransferParams,
    PodMetrics,
    PodSpec,
    StorageTier,
)
from llmd_lite.workers.base import KVPullResponse, TokenChunk, WorkerEngine
from llmd_lite.workers.gpu_profiles import (
    GpuProfile,
    ModelSpec,
    get_gpu_profile,
    kv_transfer_ms,
    step_time_ms,
)
from llmd_lite.workers.kv_events import ZmqKVEventPublisher

# Exactly 6 letters each: the fallback regex tokenizer splits letter runs every 6 chars, so a
# concatenation of these words tokenizes back into one token per word (prefix-stable).
_VOCAB = [
    "kernel", "tensor", "stream", "buffer", "packet", "thread", "socket", "router",
    "vector", "matrix", "cached", "memory", "decode", "filter", "scorer", "picker",
    "sample", "result", "tokens", "prompt", "server", "worker", "scaler", "health",
    "status", "signal", "window", "branch",
]  # fmt: skip


def sim_output_piece(seed: int, i: int) -> str:
    return _VOCAB[(seed * 2654435761 + i * 40503) % len(_VOCAB)]


class BlockManager:
    """Paged KV blocks with prefix caching, LRU-evictable cached blocks and a CPU tier."""

    def __init__(
        self, pod_id: str, *, capacity_blocks: int, cpu_capacity_blocks: int, cpu_write_through: bool = False
    ) -> None:
        self.pod_id = pod_id
        # write-through: every computed block is also copied to the CPU tier (vLLM
        # OffloadingConnector style); otherwise blocks reach CPU only when evicted from GPU.
        self.cpu_write_through = cpu_write_through
        self.capacity = max(1, capacity_blocks)
        self.cpu_capacity = max(0, cpu_capacity_blocks)
        self.in_use = 0  # blocks referenced by running sequences (hashed or anonymous)
        self.gpu_ref: dict[str, int] = {}  # resident hashed blocks -> refcount
        self.evictable: OrderedDict[str, None] = OrderedDict()  # refcount-0 cached, LRU first
        self.cpu: OrderedDict[str, None] = OrderedDict()
        self._log: list[tuple[KVEventType, StorageTier, str]] = []

    @property
    def usage(self) -> float:
        return min(1.0, self.in_use / self.capacity)

    def _to_cpu(self, h: str) -> None:
        if self.cpu_capacity <= 0:
            return
        if h in self.cpu:
            self.cpu.move_to_end(h)
            return
        self.cpu[h] = None
        self._log.append((KVEventType.BLOCK_STORED, StorageTier.CPU, h))
        while len(self.cpu) > self.cpu_capacity:
            old, _ = self.cpu.popitem(last=False)
            self._log.append((KVEventType.BLOCK_REMOVED, StorageTier.CPU, old))

    def _evict_one(self) -> None:
        h, _ = self.evictable.popitem(last=False)
        del self.gpu_ref[h]
        self._log.append((KVEventType.BLOCK_REMOVED, StorageTier.GPU, h))
        self._to_cpu(h)

    def _make_room(self, k: int) -> bool:
        if self.capacity - self.in_use < k:
            return False
        while self.capacity - self.in_use - len(self.evictable) < k:
            self._evict_one()
        return True

    def alloc_anon(self, k: int) -> bool:
        if k <= 0:
            return True
        if not self._make_room(k):
            return False
        self.in_use += k
        return True

    def free_anon(self, k: int) -> None:
        self.in_use -= k

    def acquire(self, h: str) -> None:
        ref = self.gpu_ref[h]
        if ref == 0:
            del self.evictable[h]
            self.in_use += 1
        self.gpu_ref[h] = ref + 1

    def release(self, h: str) -> None:
        ref = self.gpu_ref[h] - 1
        self.gpu_ref[h] = ref
        if ref == 0:
            self.in_use -= 1
            self.evictable[h] = None

    def promote_anon(self, h: str) -> None:
        """An anonymous block of a sequence just became full and got hash `h`."""
        if h in self.gpu_ref:  # someone computed the same block concurrently: share it
            self.acquire(h)
            self.free_anon(1)
            return
        self.gpu_ref[h] = 1
        self._log.append((KVEventType.BLOCK_STORED, StorageTier.GPU, h))
        if self.cpu_write_through:
            self._to_cpu(h)

    def check_invariants(self) -> None:
        referenced = sum(1 for r in self.gpu_ref.values() if r > 0)
        assert all(r >= 0 for r in self.gpu_ref.values())
        assert set(self.evictable) == {h for h, r in self.gpu_ref.items() if r == 0}
        assert referenced <= self.in_use <= self.capacity
        assert self.in_use + len(self.evictable) <= self.capacity
        assert len(self.cpu) <= max(0, self.cpu_capacity)

    def load_from_cpu(self, h: str) -> bool:
        # Touch first: making GPU room offloads a block to CPU, and the CPU overflow must not
        # evict the very block being reloaded.
        self.cpu.move_to_end(h)
        if not self._make_room(1):
            return False
        self.in_use += 1
        self.gpu_ref[h] = 1
        self._log.append((KVEventType.BLOCK_STORED, StorageTier.GPU, h))
        return True

    def import_blocks(self, hashes: list[str]) -> int:
        """Insert externally computed blocks (P/D transfer, P2P pull) as cached, evictable."""
        n = 0
        for h in hashes:
            if h in self.gpu_ref:
                if self.gpu_ref[h] == 0:
                    self.evictable.move_to_end(h)
                n += 1
                continue
            if self.capacity - self.in_use - len(self.evictable) < 1:
                if not self.evictable:
                    break
                self._evict_one()
            self.gpu_ref[h] = 0
            self.evictable[h] = None
            self._log.append((KVEventType.BLOCK_STORED, StorageTier.GPU, h))
            n += 1
        return n

    def evict_lru(self, count: int) -> list[str]:
        evicted: list[str] = []
        for _ in range(min(count, len(self.evictable))):
            h = next(iter(self.evictable))
            evicted.append(h)
            self._evict_one()
        return evicted

    def clear(self) -> None:
        """Drop all *cached* blocks (blocks in use by running sequences stay)."""
        for h in list(self.evictable):
            del self.gpu_ref[h]
            self._log.append((KVEventType.BLOCK_REMOVED, StorageTier.GPU, h))
        self.evictable.clear()
        for h in list(self.cpu):
            self._log.append((KVEventType.BLOCK_REMOVED, StorageTier.CPU, h))
        self.cpu.clear()

    def flush(self, publisher: ZmqKVEventPublisher) -> None:
        """Publish logged changes in order, coalescing consecutive same-(type, tier) runs."""
        if not self._log:
            return
        run_type, run_tier, run = self._log[0][0], self._log[0][1], [self._log[0][2]]
        for etype, tier, h in self._log[1:]:
            if etype == run_type and tier == run_tier:
                run.append(h)
                continue
            publisher.publish(KVEvent(event_type=run_type, pod_id=self.pod_id, block_hashes=run, tier=run_tier))
            run_type, run_tier, run = etype, tier, [h]
        publisher.publish(KVEvent(event_type=run_type, pod_id=self.pod_id, block_hashes=run, tier=run_tier))
        self._log.clear()


@dataclass(eq=False)  # identity equality: membership tests must not compare fields
class SimSeq:
    request_id: str
    token_ids: list[int]
    prompt_len: int
    max_tokens: int
    hasher: ChainedBlockHasher
    seed: int
    arrival: float
    queue: asyncio.Queue[tuple[str, int, float] | None] | None = None
    done: asyncio.Future[None] | None = None
    computed: int = 0
    held: list[str | None] = field(default_factory=list)
    n_out: int = 0
    first_token_at: float | None = None
    last_token_at: float | None = None
    promoted: int = 0  # leading held blocks already hashed (registered in the BlockManager)
    hit_tokens: int = -1  # set at first admission
    cpu_hit_tokens: int = 0
    preemptions: int = 0
    error: str | None = None


class IterationEngine:
    """One GPU (or one DP rank): continuous batching step loop over a BlockManager."""

    def __init__(
        self,
        *,
        pod_id: str,
        hw: GpuProfile,
        model: ModelSpec,
        namespace: str,
        publisher: ZmqKVEventPublisher,
        processor: PromptProcessor,
        block_size: int = DEFAULT_BLOCK_SIZE,
        capacity_blocks: int = 4096,
        cpu_capacity_blocks: int = 16384,
        max_num_seqs: int = 64,
        max_batched_tokens: int = 2048,
        tp_size: int = 1,
        time_scale: float = 1.0,
        cpu_write_through: bool = False,
    ) -> None:
        self.pod_id = pod_id
        self.hw = hw
        self.model = model
        self.namespace = namespace
        self.publisher = publisher
        self.processor = processor
        self.block_size = block_size
        self.max_num_seqs = max(1, max_num_seqs)
        self.max_batched_tokens = max(1, max_batched_tokens)
        self.tp_size = tp_size
        self.time_scale = max(0.0, time_scale)
        self.bm = BlockManager(
            pod_id,
            capacity_blocks=capacity_blocks,
            cpu_capacity_blocks=cpu_capacity_blocks,
            cpu_write_through=cpu_write_through,
        )
        self.waiting: deque[SimSeq] = deque()
        self.running: list[SimSeq] = []
        self.pending_transfers = 0
        self._wake: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None
        self._piece_ids: dict[str, int] = {}
        self.steps = 0
        self.busy_ms = 0.0
        self.completed = 0
        self.ttft_history: deque[float] = deque(maxlen=200)
        self.tpot_history: deque[float] = deque(maxlen=200)
        self.hit_history: deque[float] = deque(maxlen=200)

    # -------------------------------------------------------------- lifecycle

    def _ensure_loop(self) -> None:
        if self._task is None or self._task.done():
            self._wake = asyncio.Event()
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    def new_seq(self, request_id: str, prompt_ids: list[int], max_tokens: int, *, stream: bool) -> SimSeq:
        loop = asyncio.get_running_loop()
        hasher = ChainedBlockHasher(block_size=self.block_size, namespace=self.namespace)
        hasher.extend(prompt_ids)
        seed = hash(tuple(prompt_ids[-8:])) & 0x7FFFFFFF if prompt_ids else 0
        return SimSeq(
            request_id=request_id,
            token_ids=list(prompt_ids) or [0],
            prompt_len=max(1, len(prompt_ids)),
            max_tokens=max(1, max_tokens),
            hasher=hasher,
            seed=seed,
            arrival=clock.now(),
            queue=asyncio.Queue() if stream else None,
            done=loop.create_future(),
        )

    def submit(self, seq: SimSeq) -> None:
        self._ensure_loop()
        self.waiting.append(seq)
        assert self._wake is not None
        self._wake.set()

    def flush_events(self) -> None:
        self.bm.flush(self.publisher)

    # -------------------------------------------------------------- scheduling

    def _ensure_blocks(self, seq: SimSeq, upto_tokens: int) -> bool:
        need = -(-upto_tokens // self.block_size) - len(seq.held)
        if need <= 0:
            return True
        if not self.bm.alloc_anon(need):
            return False
        seq.held.extend([None] * need)
        return True

    def _release_all(self, seq: SimSeq) -> None:
        for h in seq.held:
            if h is None:
                self.bm.free_anon(1)
            else:
                self.bm.release(h)
        seq.held = []
        seq.promoted = 0

    def _preempt(self, seq: SimSeq) -> None:
        self._release_all(seq)
        seq.computed = 0
        seq.preemptions += 1
        self.running.remove(seq)
        self.waiting.appendleft(seq)

    def _admit(self, seq: SimSeq) -> float:
        """Prefix-cache lookup; acquire GPU hits, reload CPU hits. Returns reload bytes."""
        max_blocks = (len(seq.token_ids) - 1) // self.block_size
        hashes = seq.hasher.extend(seq.token_ids)[:max_blocks]
        reloaded = 0
        # Residency is re-checked per block: reloading a CPU block may evict a later GPU block
        # (which then sits in the CPU tier and is reloaded in turn).
        for h in hashes:
            if h in self.bm.gpu_ref:
                self.bm.acquire(h)
            elif h in self.bm.cpu and self.bm.load_from_cpu(h):
                reloaded += 1
            else:
                break
            seq.held.append(h)
        seq.computed = len(seq.held) * self.block_size
        seq.promoted = len(seq.held)
        if seq.hit_tokens < 0:
            seq.hit_tokens = seq.computed
            seq.cpu_hit_tokens = reloaded * self.block_size
        return reloaded * self.block_size * self.model.kv_bytes_per_token

    def _plan(self) -> tuple[list[tuple[SimSeq, int]], float]:
        budget = self.max_batched_tokens
        scheduled: list[tuple[SimSeq, int]] = []
        i = 0
        while i < len(self.running) and budget > 0:
            seq = self.running[i]
            n = min(len(seq.token_ids) - seq.computed, budget)
            if not self._ensure_blocks(seq, seq.computed + n):
                # Out of KV memory: preempt the newest running sequence (possibly `seq` itself,
                # in which case running[i] is now the next sequence) and retry.
                self._preempt(self.running[-1])
                continue
            scheduled.append((seq, n))
            budget -= n
            i += 1
        reload_bytes = 0.0
        while self.waiting and budget > 0 and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            rb = self._admit(seq)
            n = min(len(seq.token_ids) - seq.computed, budget)
            if not self._ensure_blocks(seq, seq.computed + n):
                self._release_all(seq)
                seq.computed = 0
                break
            self.waiting.popleft()
            self.running.append(seq)
            scheduled.append((seq, n))
            reload_bytes += rb
            budget -= n
        return scheduled, reload_bytes

    def _piece_id(self, piece: str) -> int:
        tid = self._piece_ids.get(piece)
        if tid is None:
            tid = self.processor.encode(piece)[0]
            self._piece_ids[piece] = tid
        return tid

    def _emit(self, seq: SimSeq, piece: str, tid: int, now: float) -> None:
        if seq.first_token_at is None:
            seq.first_token_at = now
        seq.last_token_at = now
        if seq.queue is not None:
            seq.queue.put_nowait((piece, tid, now))

    def _finish(self, seq: SimSeq, error: str | None = None) -> None:
        self._release_all(seq)
        if seq in self.running:
            self.running.remove(seq)
        seq.error = error
        if error is None:
            self.completed += 1
            ts = max(self.time_scale, 1e-9)
            if seq.first_token_at is not None:
                self.ttft_history.append((seq.first_token_at - seq.arrival) * 1000.0 / ts)
            if seq.n_out > 1 and seq.last_token_at is not None and seq.first_token_at is not None:
                self.tpot_history.append(
                    (seq.last_token_at - seq.first_token_at) * 1000.0 / ts / (seq.n_out - 1)
                )
            self.hit_history.append(max(0, seq.hit_tokens) / max(1, seq.prompt_len))
        if seq.queue is not None:
            seq.queue.put_nowait(None)
        if seq.done is not None and not seq.done.done():
            seq.done.set_result(None)

    def _apply(self, scheduled: list[tuple[SimSeq, int]]) -> None:
        now = clock.now()
        for seq, n in scheduled:
            if seq not in self.running:
                continue
            seq.computed += n
            full = seq.computed // self.block_size
            if full > seq.promoted:
                hashes = seq.hasher.extend(seq.token_ids)
                for idx in range(seq.promoted, full):
                    if seq.held[idx] is None:
                        seq.held[idx] = hashes[idx]
                        self.bm.promote_anon(hashes[idx])
                seq.promoted = full
            if seq.computed == len(seq.token_ids):
                piece = sim_output_piece(seq.seed, seq.n_out)
                tid = self._piece_id(piece)
                seq.token_ids.append(tid)
                seq.n_out += 1
                self._emit(seq, piece, tid, now)
                if seq.n_out >= seq.max_tokens:
                    self._finish(seq)

    async def _run(self) -> None:
        try:
            await self._loop()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a crashed step loop is a crashed pod: fail, don't hang
            for seq in list(self.running) + list(self.waiting):
                self._finish(seq, error=f"engine failure: {exc!r}")
            self.waiting.clear()
            raise

    async def _loop(self) -> None:
        assert self._wake is not None
        while True:
            if not self.running and not self.waiting:
                self._wake.clear()
                await self._wake.wait()
                continue
            scheduled, reload_bytes = self._plan()
            self.flush_events()
            if not scheduled:
                if not self.running and self.waiting:
                    self._finish(self.waiting.popleft(), error="prompt does not fit in KV cache")
                    self.flush_events()
                    continue
                self._wake.clear()
                await self._wake.wait()
                continue
            work = [(n, seq.computed) for seq, n in scheduled]
            dt = step_time_ms(self.hw, self.model, work, tp_size=self.tp_size, extra_bytes=reload_bytes)
            self.steps += 1
            self.busy_ms += dt
            await asyncio.sleep(dt / 1000.0 * self.time_scale)
            self._apply(scheduled)
            self.flush_events()

    # -------------------------------------------------------------- telemetry

    @property
    def num_waiting(self) -> int:
        return len(self.waiting) + self.pending_transfers

    @property
    def active_tokens(self) -> int:
        return sum(len(s.token_ids) for s in self.running)


class SimWorkerEngine(WorkerEngine):
    """HTTP-servable simulated pod: one IterationEngine per DP rank, one KV event stream."""

    def __init__(
        self,
        spec: PodSpec,
        *,
        gpu_capacity_blocks: int | None = None,
        cpu_capacity_blocks: int | None = None,
        max_num_seqs: int = 64,
        max_batched_tokens: int = 2048,
        block_size: int = DEFAULT_BLOCK_SIZE,
        time_scale: float = 1.0,
        bind_zmq: bool = True,
        zmq_bind_endpoint: str = "tcp://127.0.0.1:0",
        hw: GpuProfile | None = None,
        model: ModelSpec | None = None,
        processor: PromptProcessor | None = None,
        cpu_write_through: bool = False,
        # Backwards-compatible alias used by older configs.
        max_concurrent_reqs: int | None = None,
    ) -> None:
        self.spec = spec
        self.hw = hw or get_gpu_profile(spec.gpu_profile)
        self.model = model or self.hw.default_model
        self.block_size = block_size
        self.time_scale = max(0.0, time_scale)
        self.prompt_processor = processor or PromptProcessor(block_size=block_size)
        self.namespace = kv_namespace(spec.model_name, spec.model_revision)
        if max_concurrent_reqs is not None:
            max_num_seqs = max_concurrent_reqs
        if gpu_capacity_blocks is None:
            free_bytes = max(1.0, self.hw.hbm_gb * 1e9 * 0.9 * spec.tp_size - self.model.weight_bytes)
            gpu_capacity_blocks = int(free_bytes / (self.model.kv_bytes_per_token * block_size))
        if cpu_capacity_blocks is None:
            cpu_capacity_blocks = 4 * gpu_capacity_blocks

        self.publisher = ZmqKVEventPublisher(spec.pod_id)
        if bind_zmq:
            self.spec.zmq_pub_endpoint = self.publisher.bind(zmq_bind_endpoint)

        n_ranks = max(1, spec.dp_size)
        self.ranks = [
            IterationEngine(
                pod_id=spec.pod_id,
                hw=self.hw,
                model=self.model,
                namespace=self.namespace,
                publisher=self.publisher,
                processor=self.prompt_processor,
                block_size=block_size,
                capacity_blocks=max(1, gpu_capacity_blocks // n_ranks),
                cpu_capacity_blocks=cpu_capacity_blocks // n_ranks,
                max_num_seqs=max_num_seqs,
                max_batched_tokens=max_batched_tokens,
                tp_size=spec.tp_size,
                time_scale=self.time_scale,
                cpu_write_through=cpu_write_through,
            )
            for _ in range(n_ranks)
        ]
        self._http: httpx.AsyncClient | None = None
        # In-process peer lookup (DES): url -> engine, bypassing HTTP for `sim://` peers.
        self.peer_lookup: Callable[[str], SimWorkerEngine | None] | None = None
        self.p2p_pulls = 0
        self.transfers_refused = 0

    # -------------------------------------------------------------- helpers

    def _pick_rank(self, hint: int | None) -> IterationEngine:
        if hint is not None and 0 <= hint < len(self.ranks):
            return self.ranks[hint]
        return min(self.ranks, key=lambda r: (len(r.running) + r.num_waiting))

    async def _sleep_sim(self, ms: float) -> None:
        await asyncio.sleep(ms / 1000.0 * self.time_scale)

    async def _pull_p2p_blocks(self, source_url: str, block_hashes: list[str]) -> list[str]:
        if self.peer_lookup is not None:
            peer = self.peer_lookup(source_url)
            return peer.handle_kv_pull(block_hashes).found_blocks if peer is not None else []
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=2.0)
        try:
            resp = await self._http.post(
                f"{source_url.rstrip('/')}/kv/pull",
                json={"block_hashes": block_hashes, "requesting_pod_id": self.spec.pod_id},
            )
            if resp.status_code == 200:
                return list(resp.json().get("found_blocks", []))
        except Exception:
            return []
        return []

    async def _import_after_transfer(
        self, rank: IterationEngine, hashes: list[str], num_tokens: int, transport: str
    ) -> float:
        ms, _ = kv_transfer_ms(self.hw, self.model, num_tokens=num_tokens, transport=transport)
        rank.pending_transfers += 1
        try:
            await self._sleep_sim(ms)
        finally:
            rank.pending_transfers -= 1
        rank.bm.import_blocks(hashes)
        rank.flush_events()
        return ms

    # -------------------------------------------------------------- generation

    async def generate_stream(self, req: CompletionRequest) -> AsyncIterator[TokenChunk]:
        prompt_ids = self.prompt_processor.encode(req.prompt)
        rank = self._pick_rank(req.dp_rank_hint)
        meta: dict[str, Any] = {"mode": "monolithic", "dp_rank": self.ranks.index(rank)}

        if req.p2p_source_url and req.p2p_block_hashes:
            found = await self._pull_p2p_blocks(req.p2p_source_url, req.p2p_block_hashes)
            contiguous = []
            for h in req.p2p_block_hashes:
                if h not in found:
                    break
                contiguous.append(h)
            if contiguous:
                self.p2p_pulls += 1
                ms = await self._import_after_transfer(
                    rank, contiguous, len(contiguous) * self.block_size, self.spec.transport
                )
                meta.update(p2p_pulled_blocks=len(contiguous), p2p_transfer_ms=round(ms, 3))

        if req.do_remote_prefill and req.kv_transfer_params is not None:
            params = req.kv_transfer_params
            meta.update(mode="pd_decode", prefill_pod_id=params.prefill_pod_id, transport=params.transport)
            if params.kv_namespace and params.kv_namespace != self.namespace:
                # Never load KV computed by different weights; recompute locally instead.
                self.transfers_refused += 1
                meta["kv_namespace_mismatch"] = True
            else:
                ms = await self._import_after_transfer(
                    rank, params.block_hashes, params.num_tokens, params.transport
                )
                meta.update(transfer_ms=round(ms, 3), transfer_bytes=params.kv_size_bytes)

        max_tokens = 1 if req.do_remote_decode else req.max_tokens
        if req.do_remote_decode:
            meta["mode"] = "pd_prefill"
        seq = rank.new_seq(req.request_id or "", prompt_ids, max_tokens, stream=True)
        rank.submit(seq)
        assert seq.queue is not None
        idx = 0
        ts = max(self.time_scale, 1e-9)
        while True:
            item = await seq.queue.get()
            if item is None:
                break
            piece, tid, at = item
            is_final = idx + 1 >= seq.max_tokens
            ttft = ((seq.first_token_at or at) - seq.arrival) * 1000.0 / ts
            tpot = ((at - (seq.first_token_at or at)) * 1000.0 / ts / idx) if idx > 0 else 0.0
            hit_ratio = max(0, seq.hit_tokens) / max(1, seq.prompt_len)
            kv_params = None
            if is_final and req.do_remote_decode:
                _, kv_bytes = kv_transfer_ms(
                    self.hw, self.model, num_tokens=seq.prompt_len, transport=self.spec.transport
                )
                kv_params = KVTransferParams(
                    prefill_pod_id=self.spec.pod_id,
                    prefill_url=self.spec.url,
                    decode_pod_id=req.kv_transfer_params.decode_pod_id if req.kv_transfer_params else None,
                    block_hashes=seq.hasher.hashes[: seq.prompt_len // self.block_size],
                    num_tokens=seq.prompt_len,
                    kv_size_bytes=int(kv_bytes),
                    transport=self.spec.transport,
                    prefill_ttft_ms=ttft,
                    first_token=piece,
                    first_token_id=tid,
                    kv_namespace=self.namespace,
                )
            yield TokenChunk(
                text=piece,
                token_index=idx,
                is_first=idx == 0,
                is_final=is_final,
                ttft_ms=ttft,
                tpot_ms=tpot,
                prompt_tokens=seq.prompt_len,
                uncached_prompt_tokens=seq.prompt_len - max(0, seq.hit_tokens),
                prefix_hit_ratio=hit_ratio,
                kv_transfer_params=kv_params,
                token_id=tid,
                metadata={
                    **meta,
                    "gpu_hit_tokens": max(0, seq.hit_tokens) - seq.cpu_hit_tokens,
                    "cpu_hit_tokens": seq.cpu_hit_tokens,
                    "preemptions": seq.preemptions,
                },
            )
            idx += 1
        if seq.error is not None:
            raise RuntimeError(seq.error)

    # -------------------------------------------------------------- telemetry & admin

    def get_metrics(self) -> PodMetrics:
        ttft = [x for r in self.ranks for x in r.ttft_history]
        tpot = [x for r in self.ranks for x in r.tpot_history]
        hits = [x for r in self.ranks for x in r.hit_history]
        in_use = sum(r.bm.in_use for r in self.ranks)
        cap = sum(r.bm.capacity for r in self.ranks)
        cpu_cap = sum(r.bm.cpu_capacity for r in self.ranks)
        return PodMetrics(
            num_requests_running=sum(len(r.running) for r in self.ranks),
            num_requests_waiting=sum(r.num_waiting for r in self.ranks),
            gpu_cache_usage_perc=min(1.0, in_use / max(1, cap)),
            cpu_cache_usage_perc=(sum(len(r.bm.cpu) for r in self.ranks) / cpu_cap) if cpu_cap else 0.0,
            prefix_cache_hit_rate=float(np.mean(hits)) if hits else 0.0,
            active_tokens=sum(r.active_tokens for r in self.ranks),
            kv_events_seq=self.publisher.seq,
            avg_ttft_ms=float(np.mean(ttft)) if ttft else 0.0,
            avg_tpot_ms=float(np.mean(tpot)) if tpot else 0.0,
            p90_ttft_ms=float(np.percentile(ttft, 90)) if ttft else 0.0,
            p90_tpot_ms=float(np.percentile(tpot, 90)) if tpot else 0.0,
            total_completed=sum(r.completed for r in self.ranks),
            healthy=True,
            dp_ranks=(
                [
                    DpRankState(
                        dp_rank=i,
                        active_requests=len(r.running),
                        waiting_requests=r.num_waiting,
                        kv_cache_usage=r.bm.usage,
                    )
                    for i, r in enumerate(self.ranks)
                ]
                if len(self.ranks) > 1
                else []
            ),
            scraped_at=clock.now(),
        )

    def kv_snapshot(self) -> KVSnapshot:
        with self.publisher.lock:
            gpu: set[str] = set()
            cpu: set[str] = set()
            for r in self.ranks:
                r.flush_events()
                gpu.update(r.bm.gpu_ref)
                cpu.update(r.bm.cpu)
            return KVSnapshot(
                pod_id=self.spec.pod_id,
                epoch=self.publisher.epoch,
                seq=self.publisher.seq,
                gpu_blocks=sorted(gpu),
                cpu_blocks=sorted(cpu),
            )

    def handle_kv_pull(self, block_hashes: list[str]) -> KVPullResponse:
        """Serve blocks from the CPU tier only (the source GPU is never touched)."""
        found = [h for h in block_hashes if any(h in r.bm.cpu for r in self.ranks)]
        return KVPullResponse(
            source_pod_id=self.spec.pod_id,
            found_blocks=found,
            tier_by_block={h: StorageTier.CPU.value for h in found},
            transfer_bytes=int(len(found) * self.block_size * self.model.kv_bytes_per_token),
        )

    def fetch_kv_transfer(self, transfer_id: str) -> dict[str, Any] | None:
        return None  # simulated transfers carry block hashes inline in KVTransferParams

    def evict_gpu_blocks(self, count: int) -> list[str]:
        evicted = self.ranks[0].bm.evict_lru(count)
        self.ranks[0].flush_events()
        return evicted

    def reset_cache(self) -> None:
        for r in self.ranks:
            r.bm.clear()
            r.flush_events()

    async def aclose(self) -> None:
        for r in self.ranks:
            await r.stop()
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        self.close()

    def close(self) -> None:
        self.publisher.close()
