"""Approximate vs precise KV index over real ZMQ, resync/convergence, revision safety, P2P, prefix store."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from llmd_lite.cluster import LocalServer, find_free_port
from llmd_lite.epp.kv_index import ApproximatePrefixIndexer, PreciseKVIndexer
from llmd_lite.protocol.hashing import kv_namespace
from llmd_lite.protocol.prompt import PromptProcessor
from llmd_lite.protocol.types import (
    CompletionRequest,
    KVEventType,
    KVSnapshot,
    KVTransferParams,
    PodSpec,
    StorageTier,
)
from llmd_lite.sim.virtual_loop import run_virtual
from llmd_lite.workers.base import create_worker_app
from llmd_lite.workers.kv_events import ZmqKVEventPublisher
from llmd_lite.workers.prefix_store import CacheOps, PrefixKVStore
from llmd_lite.workers.sim_engine import SimWorkerEngine

PROC = PromptProcessor()


def _ns(rev: str = "v1") -> str:
    return kv_namespace("Qwen2.5-1.5B-Instruct", rev)


async def _run(eng: SimWorkerEngine, prompt: str, n: int = 2, **kw: object) -> list:
    return [c async for c in eng.generate_stream(CompletionRequest(prompt=prompt, max_tokens=n, **kw))]


def _index_matches_snapshot(idx: PreciseKVIndexer, eng: SimWorkerEngine) -> bool:
    snap = eng.kv_snapshot()
    pid = eng.spec.pod_id
    return idx.resident_blocks(pid, StorageTier.GPU) == set(snap.gpu_blocks) and idx.resident_blocks(
        pid, StorageTier.CPU
    ) == set(snap.cpu_blocks)


def test_speculative_indexing_ttl_and_confirmation() -> None:
    async def main() -> None:
        idx = PreciseKVIndexer(speculative_ttl_s=0.15, enable_zmq=False)
        prompt = PROC.prepare(prompt="Speculative prefix caching prevents cold stampedes. " * 6)
        idx.record_routed("pod-0", prompt, _ns())
        m1 = idx.match("pod-0", prompt, _ns())
        assert m1.speculative_matched == m1.total_blocks > 0
        assert m1.weighted_score == pytest.approx(0.9)
        await asyncio.sleep(0.2)
        assert idx.match("pod-0", prompt, _ns()).matched_blocks == 0

    run_virtual(main())


@pytest.mark.asyncio
async def test_real_zmq_multi_epp_tiering_and_cpu_tier_p2p_pull() -> None:
    p0, p1 = find_free_port(), find_free_port()
    spec0 = PodSpec(pod_id="w0", url=f"http://127.0.0.1:{p0}")
    spec1 = PodSpec(pod_id="w1", url=f"http://127.0.0.1:{p1}")
    # 50 GPU blocks: the ~19-block prompt + the ~43-block filler don't fit together -> offload.
    eng0 = SimWorkerEngine(spec0, gpu_capacity_blocks=50, cpu_capacity_blocks=200, time_scale=0.005)
    eng1 = SimWorkerEngine(spec1, gpu_capacity_blocks=50, cpu_capacity_blocks=200, time_scale=0.005)
    srv0, srv1 = LocalServer(create_worker_app(eng0), port=p0), LocalServer(create_worker_app(eng1), port=p1)
    await srv0.start()
    await srv1.start()

    async def fetch(spec: PodSpec) -> KVSnapshot:
        async with httpx.AsyncClient() as c:
            return KVSnapshot.model_validate((await c.get(f"{spec.url}/kv/snapshot")).json())

    approx = ApproximatePrefixIndexer()
    epp_a, epp_b = PreciseKVIndexer(snapshot_fetcher=fetch), PreciseKVIndexer(snapshot_fetcher=fetch)
    for idx in (epp_a, epp_b):
        idx.start()
        for sp in (spec0, spec1):
            idx.discover_pod(sp)
    await asyncio.sleep(0.1)

    text = "Precise KV cache management with chained block hashes over ZMQ. " * 12
    prompt = PROC.prepare(prompt=text)
    filler = "Eviction pressure data filling GPU blocks so old blocks move to CPU. " * 25
    try:
        approx.record_routed("w0", prompt, _ns())
        async with httpx.AsyncClient(timeout=10.0) as client:
            assert (await client.post(f"{srv0.url}/v1/completions", json={"prompt": text, "max_tokens": 4})).status_code == 200
            await asyncio.sleep(0.1)
            # EPP-B never routed anything; it learned w0's blocks purely from events.
            assert epp_b.match("w0", prompt, _ns()).weighted_score == pytest.approx(1.0)

            await client.post(f"{srv0.url}/v1/completions", json={"prompt": filler, "max_tokens": 2})
            await asyncio.sleep(0.1)
            assert approx.match("w0", prompt, _ns()).weighted_score == pytest.approx(1.0)  # ghost hit
            m_cpu = epp_a.match("w0", prompt, _ns())
            assert m_cpu.cpu_matched > 0 and m_cpu.weighted_score < 1.0
            assert _index_matches_snapshot(epp_a, eng0) and _index_matches_snapshot(epp_b, eng0)

            peer, url, blocks = epp_a.find_p2p_source("w1", prompt, _ns(), {"w0": srv0.url})
            assert peer == "w0" and blocks
            # A peer of a different revision is never a candidate (caller filters by namespace)
            # and its blocks could not match anyway: v2 hashes differ.
            assert epp_a.find_p2p_source("w1", prompt, _ns("v2"), {"w0": srv0.url})[0] is None

            # Latency is NOT asserted here: with time_scale << 1 wall-clock overhead dominates.
            # The P2P latency trade-off is measured on the virtual clock (experiments/03).
            warm = await client.post(
                f"{srv1.url}/v1/completions",
                json={"prompt": text, "max_tokens": 2, "p2p_source_url": url, "p2p_block_hashes": blocks},
            )
            meta = warm.json()["llmd_meta"]
            assert meta["p2p_pulled_blocks"] == len(blocks)
            assert meta["gpu_hit_tokens"] >= len(blocks) * 16
    finally:
        for idx in (epp_a, epp_b):
            await idx.stop()
        await srv0.stop()
        await srv1.stop()
        await eng0.aclose()
        await eng1.aclose()


def _sim_pod(pid: str = "w0", rev: str = "v1") -> SimWorkerEngine:
    return SimWorkerEngine(
        PodSpec(pod_id=pid, url=f"sim://{pid}", model_revision=rev),
        gpu_capacity_blocks=30,
        cpu_capacity_blocks=60,
        bind_zmq=False,
    )


def test_index_converges_after_dropped_events_restart_and_lost_tail() -> None:
    async def main() -> None:
        eng = _sim_pod()
        delivered: list = []

        def connect(idx: PreciseKVIndexer) -> None:
            eng.publisher.add_local_listener(lambda ev: asyncio.get_running_loop().call_later(0.001, idx.apply_event, ev))

        async def fetch(spec: PodSpec) -> KVSnapshot:
            await asyncio.sleep(0.002)
            return eng.kv_snapshot()

        idx = PreciseKVIndexer(enable_zmq=False, snapshot_fetcher=fetch, tail_grace_s=0.2)
        connect(idx)
        idx.discover_pod(eng.spec)
        eng.publisher.add_local_listener(delivered.append)

        # 1) Drop every 3rd event (HWM overflow / slow joiner) while the cache churns.
        eng.publisher.drop_filter = lambda ev: ev.seq % 3 == 0
        for i in range(12):
            await _run(eng, f"document {i} " * 40)
        eng.publisher.drop_filter = None
        await _run(eng, "one more request to deliver a post-gap event " * 4)
        await asyncio.sleep(0.05)
        assert idx.gaps_detected > 0 and idx.resyncs_completed >= 1
        assert _index_matches_snapshot(idx, eng)

        # 2) EPP restart: a brand-new index (empty) converges via the discovery snapshot.
        fresh = PreciseKVIndexer(enable_zmq=False, snapshot_fetcher=fetch)
        connect(fresh)
        fresh.discover_pod(eng.spec)
        await asyncio.sleep(0.05)
        assert _index_matches_snapshot(fresh, eng)

        # 3) Lost tail: the LAST events are dropped, so no later event reveals the gap.
        eng.publisher.drop_filter = lambda ev: True
        await _run(eng, "tail request whose events are all lost " * 10)
        eng.publisher.drop_filter = None
        assert not _index_matches_snapshot(idx, eng)
        for _ in range(3):  # the scraper keeps reporting the worker's seq
            idx.observe_scraped_seq("w0", eng.publisher.seq)
            await asyncio.sleep(0.15)
        assert _index_matches_snapshot(idx, eng)
        await eng.aclose()

    run_virtual(main())


def test_decode_refuses_kv_from_a_different_revision() -> None:
    async def main() -> None:
        prefill_v1, decode_v2 = _sim_pod("p", "v1"), _sim_pod("d", "v2")
        text = "cross revision kv must never be reused " * 20
        chunks = await _run(prefill_v1, text, 1, do_remote_decode=True)
        params = chunks[-1].kv_transfer_params
        assert isinstance(params, KVTransferParams) and params.kv_namespace == _ns("v1")
        out = await _run(decode_v2, text, 3, do_remote_prefill=True, kv_transfer_params=params)
        assert out[-1].metadata.get("kv_namespace_mismatch") is True
        assert decode_v2.transfers_refused == 1
        assert out[-1].prefix_hit_ratio == 0.0  # recomputed locally
        # Same revision: accepted and reused.
        decode_v1 = _sim_pod("d1", "v1")
        ok = await _run(decode_v1, text, 3, do_remote_prefill=True, kv_transfer_params=params)
        assert ok[-1].prefix_hit_ratio > 0.9
        for e in (prefill_v1, decode_v2, decode_v1):
            await e.aclose()

    run_virtual(main())


class _FakeCache:
    """Stands in for an MLX KV cache: a list of token positions."""

    def __init__(self, n: int) -> None:
        self.n = n


def _fake_ops(saved: dict[Path, int]) -> CacheOps:
    def save(p: Path, c: _FakeCache) -> None:
        saved[p] = c.n
        p.write_text(str(c.n))

    def trim_to(c: _FakeCache, n: int) -> _FakeCache:
        c.n = min(c.n, n)
        return c

    return CacheOps(
        copy=lambda c: _FakeCache(c.n),
        trim_to=trim_to,
        num_tokens=lambda c: c.n,
        save=save,
        load=lambda p: _FakeCache(int(p.read_text())),
    )


def test_prefix_store_serves_every_published_block(tmp_path: Path) -> None:
    pub = ZmqKVEventPublisher("m0")
    events: list = []
    pub.add_local_listener(events.append)
    store = PrefixKVStore(
        "m0", block_size=4, gpu_capacity_tokens=40, cpu_capacity_entries=2, offload_dir=tmp_path,
        publisher=pub, ops=_fake_ops({}),
    )
    a = ["a1", "a2", "a3", "a4", "a5"]
    store.insert(a, _FakeCache(20))
    stored = [h for e in events if e.event_type == KVEventType.BLOCK_STORED for h in e.block_hashes]
    assert stored == a
    # Partial-prefix request (shares 3 blocks then diverges) is served from the 5-block entry.
    cache, n = store.fetch(["a1", "a2", "a3", "x4"], max_blocks=4)
    assert n == 12 and cache.n == 12
    assert store.gpu[next(iter(store.gpu))].cache.n == 20  # stored entry was not mutated
    # Every published block is servable at its own prefix length.
    for k in range(1, 6):
        assert store.fetch(a[:k] + ["zz"], max_blocks=10)[1] == 4 * k
    # A longer chain dominates (replaces) its prefix without remove/store churn for shared blocks.
    events.clear()
    store.insert(a + ["a6", "a7"], _FakeCache(28))
    assert [e.block_hashes for e in events] == [["a6", "a7"]] and len(store.gpu) == 1
    # Capacity eviction offloads to the CPU tier with matching events, and promotion works.
    events.clear()
    store.insert(["b1", "b2", "b3", "b4"], _FakeCache(16))  # 28 + 16 > 40 -> evict LRU a-chain
    kinds = [(e.event_type, e.tier) for e in events]
    assert (KVEventType.BLOCK_REMOVED, StorageTier.GPU) in kinds and (KVEventType.BLOCK_STORED, StorageTier.CPU) in kinds
    assert set(store.blocks(StorageTier.CPU)) == set(a + ["a6", "a7"])
    cache, n = store.fetch(a + ["a6", "q"], max_blocks=10)
    assert n == 24 and "a1" in store.blocks(StorageTier.GPU)
