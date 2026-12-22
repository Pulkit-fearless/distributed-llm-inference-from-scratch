"""Local multi-service cluster harness (real Uvicorn HTTP servers + ZMQ PUB/SUB).

Used by `llmd-lite demo`, functional experiments and end-to-end integration tests so every
component (Workers, Sidecars, EPP, Proxy, BatchProcessor) talks over real HTTP/SSE and real
ZeroMQ sockets on localhost. The EPP scrapes worker `/metrics` over HTTP like production (no
in-process "oracle" metrics). Quantitative experiments use the virtual-clock DES instead
(llmd_lite/sim/des.py), because wall-clock HTTP overhead does not scale with `time_scale`.
"""

from __future__ import annotations

import asyncio
import socket
from dataclasses import dataclass, field
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI

from llmd_lite.batch.processor import BatchProcessorConfig, GatedBatchProcessor
from llmd_lite.epp.server import EndpointPicker, create_epp_app
from llmd_lite.protocol.types import GpuProfileName, PodRole, PodSpec, RoutingMode
from llmd_lite.proxy.server import InferenceProxy, TenantRegistry, create_proxy_app
from llmd_lite.sidecar.routing_sidecar import RoutingSidecar, create_sidecar_app
from llmd_lite.workers.base import WorkerEngine, create_worker_app
from llmd_lite.workers.sim_engine import SimWorkerEngine


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LocalServer:
    """Runs a FastAPI app on `127.0.0.1:<port>` inside the current asyncio event loop."""

    def __init__(self, app: FastAPI, port: int | None = None, host: str = "127.0.0.1") -> None:
        self.app = app
        self.host = host
        self.port = port or find_free_port()
        self.url = f"http://{self.host}:{self.port}"
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task[None] | None = None

    async def start(self, *, ready_timeout_s: float = 10.0) -> str:
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="error",
            access_log=False,
        )
        server = uvicorn.Server(config)
        # Prevent uvicorn from hijacking Ctrl-C signal handlers inside tests/multi-server runs
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._server = server
        self._task = asyncio.create_task(server.serve())

        deadline = asyncio.get_event_loop().time() + ready_timeout_s
        async with httpx.AsyncClient(timeout=1.0) as client:
            while asyncio.get_event_loop().time() < deadline:
                try:
                    resp = await client.get(f"{self.url}/health")
                    if resp.status_code == 200:
                        return self.url
                except Exception:
                    pass
                await asyncio.sleep(0.02)
        raise RuntimeError(f"Server on {self.url} failed to become healthy within {ready_timeout_s}s")

    async def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=3.0)
            except (TimeoutError, asyncio.CancelledError):
                self._task.cancel()
            self._task = None


@dataclass
class LocalCluster:
    """Manages a complete local llmd-lite cluster (Workers + optional Sidecars + EPP + Proxy)."""

    epp: EndpointPicker
    epp_server: LocalServer
    proxy: InferenceProxy
    proxy_server: LocalServer
    workers: dict[str, tuple[WorkerEngine, LocalServer]] = field(default_factory=dict)
    sidecars: dict[str, tuple[RoutingSidecar, LocalServer]] = field(default_factory=dict)
    batch_processor: GatedBatchProcessor | None = None

    @property
    def proxy_url(self) -> str:
        return self.proxy_server.url

    @property
    def epp_url(self) -> str:
        return self.epp_server.url

    async def stop(self) -> None:
        if self.batch_processor is not None:
            await self.batch_processor.shutdown()
        await self.proxy_server.stop()
        await self.proxy.aclose()
        await self.epp_server.stop()
        await self.epp.stop()
        for sidecar, srv in self.sidecars.values():
            await srv.stop()
            await sidecar.aclose()
        for engine, srv in self.workers.values():
            await srv.stop()
            await engine.aclose()


async def start_sim_cluster(
    *,
    worker_configs: list[dict[str, Any]],
    epp: EndpointPicker | None = None,
    routing_mode: RoutingMode = RoutingMode.MONOLITHIC,
    tenant_registry: TenantRegistry | None = None,
    enable_batch: bool = False,
    time_scale: float = 0.02,
    bind_zmq: bool = True,
    scrape_interval_s: float = 0.05,
    proxy_port: int | None = None,
    epp_port: int | None = None,
) -> LocalCluster:
    """Spin up a full real-HTTP + real-ZMQ local cluster with simulated GPU workers."""
    picker = epp or EndpointPicker(routing_mode=routing_mode)
    picker.data_layer.scrape_interval_s = scrape_interval_s

    workers: dict[str, tuple[WorkerEngine, LocalServer]] = {}
    sidecars: dict[str, tuple[RoutingSidecar, LocalServer]] = {}

    for idx, cfg in enumerate(worker_configs):
        pod_id = cfg.get("pod_id", f"worker-{idx}")
        port = cfg.get("port") or find_free_port()
        role = PodRole(cfg.get("role", PodRole.MONOLITHIC))
        gpu = GpuProfileName(cfg.get("gpu_profile", GpuProfileName.H100_SXM))
        spec = PodSpec(
            pod_id=pod_id,
            url=f"http://127.0.0.1:{port}",
            role=role,
            gpu_profile=gpu,
            tp_size=int(cfg.get("tp_size", 1)),
            model_revision=str(cfg.get("model_revision", "v1")),
            transport=str(cfg.get("transport", "rdma")),
            dp_size=int(cfg.get("dp_size", 1)),
            ep_size=int(cfg.get("ep_size", 1)),
        )
        engine = SimWorkerEngine(
            spec,
            gpu_capacity_blocks=cfg.get("gpu_capacity_blocks"),
            cpu_capacity_blocks=cfg.get("cpu_capacity_blocks"),
            max_num_seqs=int(cfg.get("max_num_seqs", cfg.get("max_concurrent_reqs", 64))),
            max_batched_tokens=int(cfg.get("max_batched_tokens", 2048)),
            time_scale=float(cfg.get("time_scale", time_scale)),
            bind_zmq=bind_zmq,
        )
        w_server = LocalServer(create_worker_app(engine), port=port)
        await w_server.start()
        workers[pod_id] = (engine, w_server)

        # Attach a RoutingSidecar automatically to every DECODE pod
        if role == PodRole.DECODE:
            sc_port = find_free_port()
            sidecar = RoutingSidecar(decode_pod_id=pod_id, local_decode_url=w_server.url)
            sc_server = LocalServer(create_sidecar_app(sidecar), port=sc_port)
            await sc_server.start()
            spec.sidecar_url = sc_server.url
            sidecars[pod_id] = (sidecar, sc_server)

        picker.register_pod(spec)

    epp_server = LocalServer(create_epp_app(picker), port=epp_port)
    await epp_server.start()
    picker.start()
    # Wait for the first full scrape so pods don't start out "stale" (= no headroom).
    for _ in range(200):
        if all(s.metrics.scraped_at > 0 and s.metrics.healthy for s in picker.data_layer.list_snapshots()):
            break
        await asyncio.sleep(0.01)

    proxy_port = proxy_port or find_free_port()
    internal_token = "llmd-internal-batch"
    proxy = InferenceProxy(
        epp_url=epp_server.url,
        tenant_registry=tenant_registry or TenantRegistry(),
        trust_internal_caller_token=internal_token,
    )
    batch_proc: GatedBatchProcessor | None = None
    if enable_batch:
        batch_proc = GatedBatchProcessor(
            proxy_url=f"http://127.0.0.1:{proxy_port}",
            saturation_fn=picker.flow_controller.saturation,
            config=BatchProcessorConfig(internal_caller_token=internal_token),
        )
    proxy_server = LocalServer(
        create_proxy_app(proxy, batch_processor=batch_proc),
        port=proxy_port,
    )
    await proxy_server.start()

    # Give ZMQ SUB sockets a moment to connect; anything missed is recovered by the
    # indexer's snapshot resync on discovery.
    if bind_zmq:
        await asyncio.sleep(0.05)

    return LocalCluster(
        epp=picker,
        epp_server=epp_server,
        proxy=proxy,
        proxy_server=proxy_server,
        workers=workers,
        sidecars=sidecars,
        batch_processor=batch_proc,
    )
