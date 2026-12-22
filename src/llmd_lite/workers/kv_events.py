"""Real ZeroMQ PUB/SUB event transport for Precise KV-Cache Indexing (Milestone 3).

Why ZMQ PUB/SUB?
In llm-d, multiple independent EPP replicas need real-time visibility into KV block stores
and evictions across all vLLM/SGLang workers. Polling `/metrics` cannot tell you *which*
prefix hashes were evicted. ZMQ PUB on each worker fans out `BlockStored`, `BlockRemoved`,
and `AllBlocksCleared` events to every subscribed EPP with sub-millisecond overhead and
zero backpressure on the GPU inference loop.

What PUB/SUB does NOT give you: delivery. A SUB that connects after the PUB started misses
everything before ("slow joiner"), a full HWM drops messages silently, and an EPP restart
starts from an empty index. So every event carries `(epoch, seq)`: `seq` is contiguous per
publisher incarnation and `epoch` changes when the worker restarts. The indexer detects gaps
(or a new epoch) and resyncs that pod from the worker's `/kv/snapshot` endpoint (a full
state transfer tagged with the seq it reflects). vLLM solves the same problem differently:
its publisher keeps a replay buffer behind an optional `replay_endpoint` ROUTER socket.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import uuid
from collections.abc import Callable
from typing import Any

import zmq
import zmq.asyncio

from llmd_lite.protocol.types import KVEvent


class ZmqKVEventPublisher:
    """Per-worker ZMQ PUB socket emitting JSON-serialized KVEvents."""

    def __init__(self, pod_id: str, bind_endpoint: str | None = None) -> None:
        self.pod_id = pod_id
        self._ctx = zmq.Context.instance()
        self._socket: zmq.Socket[bytes] | None = None
        self._seq = 0
        self.epoch = uuid.uuid4().hex[:12]
        self.endpoint: str | None = None
        self._local_listeners: list[Callable[[KVEvent], Any]] = []
        # ZMQ sockets are not thread-safe and the MLX engine publishes from its generation
        # thread; the lock also makes (seq, send) atomic w.r.t. snapshots.
        self.lock = threading.RLock()
        self.drop_filter: Callable[[KVEvent], bool] | None = None  # fault injection in tests
        if bind_endpoint is not None:
            self.bind(bind_endpoint)

    @property
    def seq(self) -> int:
        return self._seq

    def bind(self, endpoint: str = "tcp://127.0.0.1:0") -> str:
        if self._socket is not None:
            return self.endpoint or endpoint
        sock = self._ctx.socket(zmq.PUB)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.SNDHWM, 10_000)
        sock.bind(endpoint)
        actual = sock.getsockopt_string(zmq.LAST_ENDPOINT)
        self._socket = sock
        self.endpoint = actual
        return actual

    def add_local_listener(self, callback: Callable[[KVEvent], Any]) -> None:
        """Optional in-process listener for deterministic zero-race testing alongside ZMQ."""
        self._local_listeners.append(callback)

    def publish(self, event: KVEvent) -> KVEvent:
        with self.lock:
            self._seq += 1
            event.seq = self._seq
            event.epoch = self.epoch
            event.pod_id = self.pod_id
            if self.drop_filter is not None and self.drop_filter(event):
                return event  # simulated loss (HWM overflow / slow joiner)
            if self._socket is not None:
                payload = event.model_dump_json().encode("utf-8")
                # Topic frame = pod_id so EPPs can subscribe to all ("") or specific pods
                with contextlib.suppress(zmq.Again):
                    self._socket.send_multipart(
                        [self.pod_id.encode("utf-8"), payload], flags=zmq.NOBLOCK
                    )
            listeners = list(self._local_listeners)
        for listener in listeners:
            listener(event)
        return event

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None


class ZmqKVEventSubscriber:
    """Async ZMQ SUB receiver attached to an EPP's PreciseKVIndexer.

    Supports Pod Discovery: dynamically connect/disconnect worker PUB endpoints as pods
    scale up, scale down, or roll across revisions. Multiple EPPs can independently connect
    to the exact same worker PUB sockets!
    """

    def __init__(self, on_event: Callable[[KVEvent], Any]) -> None:
        self._on_event = on_event
        self._ctx = zmq.asyncio.Context.instance()
        self._socket: zmq.asyncio.Socket | None = None
        self._connected_endpoints: set[str] = set()
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self.events_received = 0

    def start(self) -> None:
        if self._running:
            return
        self._socket = self._ctx.socket(zmq.SUB)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.RCVHWM, 50_000)
        self._socket.setsockopt_string(zmq.SUBSCRIBE, "")
        for ep in self._connected_endpoints:
            self._socket.connect(ep)
        self._running = True
        self._task = asyncio.create_task(self._recv_loop())

    def connect(self, endpoint: str) -> None:
        if not endpoint or endpoint in self._connected_endpoints:
            return
        self._connected_endpoints.add(endpoint)
        if self._socket is not None:
            self._socket.connect(endpoint)

    def disconnect(self, endpoint: str) -> None:
        if endpoint not in self._connected_endpoints:
            return
        self._connected_endpoints.remove(endpoint)
        if self._socket is not None:
            with contextlib.suppress(zmq.ZMQError):
                self._socket.disconnect(endpoint)

    async def _recv_loop(self) -> None:
        assert self._socket is not None
        while self._running:
            try:
                frames = await self._socket.recv_multipart()
                if len(frames) >= 2:
                    raw = frames[1].decode("utf-8")
                    event = KVEvent.model_validate(json.loads(raw))
                    self.events_received += 1
                    self._on_event(event)
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(0.01)

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None
