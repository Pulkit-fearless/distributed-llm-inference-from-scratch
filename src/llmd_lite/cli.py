"""CLI entrypoint (`llmd-lite`) for running workers (`sim` | `mlx`), EPP, Proxy, Sidecar, or demo."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

import uvicorn

from llmd_lite.cluster import LocalServer, find_free_port, start_sim_cluster
from llmd_lite.epp.server import EndpointPicker, create_epp_app
from llmd_lite.protocol.prompt import PromptProcessor
from llmd_lite.protocol.types import GpuProfileName, PodRole, PodSpec, RoutingMode
from llmd_lite.proxy.server import InferenceProxy, create_proxy_app
from llmd_lite.sidecar.routing_sidecar import RoutingSidecar, create_sidecar_app
from llmd_lite.workers.base import WorkerEngine, create_worker_app
from llmd_lite.workers.sim_engine import SimWorkerEngine


def _build_worker_engine(args: argparse.Namespace) -> WorkerEngine:
    spec = PodSpec(
        pod_id=args.pod_id,
        url=f"http://{args.advertise_host}:{args.port}",
        role=PodRole(args.role),
        gpu_profile=GpuProfileName(args.gpu),
        tp_size=args.tp_size,
        model_name=args.model,
        model_revision=args.revision,
        transport=args.transport,
    )
    zmq_bind = f"tcp://0.0.0.0:{args.zmq_port}" if args.zmq_port else "tcp://127.0.0.1:0"
    if args.backend == "mlx":
        from llmd_lite.workers.mlx_engine import MLX_AVAILABLE, MlxWorkerEngine

        if not MLX_AVAILABLE:
            print(
                "Error: --backend mlx requires optional dependencies. Run `uv sync --extra mlx`.",
                file=sys.stderr,
            )
            sys.exit(1)
        return MlxWorkerEngine(spec, model_id=args.model, zmq_bind_endpoint=zmq_bind)
    return SimWorkerEngine(
        spec,
        gpu_capacity_blocks=args.gpu_blocks,
        cpu_capacity_blocks=args.cpu_blocks,
        time_scale=args.time_scale,
        zmq_bind_endpoint=zmq_bind,
    )


def _epp_prompt_processor(tokenizer_id: str | None) -> PromptProcessor:
    """The EPP must tokenize exactly like the workers: the model's tokenizer for MLX pods."""
    return PromptProcessor.from_pretrained(tokenizer_id) if tokenizer_id else PromptProcessor()


async def _run_demo(args: argparse.Namespace) -> None:
    if args.backend == "mlx":
        from llmd_lite.workers.mlx_engine import MLX_AVAILABLE, MlxWorkerEngine

        if not MLX_AVAILABLE:
            print(
                "Error: --backend mlx requires `uv sync --extra mlx` on Apple Silicon.",
                file=sys.stderr,
            )
            sys.exit(1)
        # Live MLX demo: 1..N local MLX workers (or 1 prefill + 1 decode) + EPP + Proxy.
        import mlx_lm

        model_and_tokenizer = mlx_lm.load(args.model)  # shared weights across local engines
        picker = EndpointPicker(
            routing_mode=RoutingMode(args.mode),
            prompt_processor=PromptProcessor(model_and_tokenizer[1]),
        )
        servers: list[LocalServer] = []
        sidecars: list[RoutingSidecar] = []
        engines: list[WorkerEngine] = []
        roles = (
            [PodRole.PREFILL, PodRole.DECODE]
            if args.mode == "pd_disagg"
            else [PodRole.MONOLITHIC] * args.workers
        )
        for i, role in enumerate(roles):
            port = 8001 + i
            spec = PodSpec(
                pod_id=f"mlx-{role.value}-{i}",
                url=f"http://127.0.0.1:{port}",
                role=role,
                gpu_profile=GpuProfileName.M4_PRO,
                model_name=args.model,
                transport="mlx_local",
            )
            eng = MlxWorkerEngine(spec, model_id=args.model, model_and_tokenizer=model_and_tokenizer)
            engines.append(eng)
            srv = LocalServer(create_worker_app(eng), port=port)
            await srv.start()
            servers.append(srv)
            if role == PodRole.DECODE:
                sc_port = find_free_port()
                sc = RoutingSidecar(decode_pod_id=spec.pod_id, local_decode_url=srv.url)
                sidecars.append(sc)
                sc_srv = LocalServer(create_sidecar_app(sc), port=sc_port)
                await sc_srv.start()
                servers.append(sc_srv)
                spec.sidecar_url = sc_srv.url
            picker.register_pod(spec)

        epp_srv = LocalServer(create_epp_app(picker), port=args.epp_port)
        await epp_srv.start()
        picker.start()
        proxy = InferenceProxy(epp_url=epp_srv.url)
        proxy_srv = LocalServer(create_proxy_app(proxy), port=args.proxy_port)
        await proxy_srv.start()
        print(f"llmd-lite MLX cluster ready: Proxy={proxy_srv.url} EPP={epp_srv.url}", flush=True)
        print("Try: curl -s http://127.0.0.1:8080/v1/completions -H 'Content-Type: application/json' "
              '-d \'{"prompt": "Explain KV cache prefix sharing in one sentence.", "max_tokens": 32}\'')
        try:
            await asyncio.Event().wait()
        finally:
            await proxy_srv.stop()
            await proxy.aclose()
            await epp_srv.stop()
            await picker.stop()
            for srv in servers:
                await srv.stop()
            for sc in sidecars:
                await sc.aclose()
            for e in engines:
                await e.aclose()
        return

    # Simulator demo cluster
    configs: list[dict[str, Any]] = []
    if args.mode == "pd_disagg":
        n_p = max(1, args.workers // 2)
        n_d = max(1, args.workers - n_p)
        for i in range(n_p):
            configs.append({"pod_id": f"prefill-{i}", "role": "prefill", "gpu_profile": "h100_sxm"})
        for i in range(n_d):
            configs.append({"pod_id": f"decode-{i}", "role": "decode", "gpu_profile": "h100_sxm"})
    else:
        for i in range(args.workers):
            configs.append({"pod_id": f"worker-{i}", "role": "monolithic", "gpu_profile": "h100_sxm"})

    cluster = await start_sim_cluster(
        worker_configs=configs,
        routing_mode=RoutingMode(args.mode),
        enable_batch=True,
        time_scale=args.time_scale,
        proxy_port=args.proxy_port,
        epp_port=args.epp_port,
    )
    print(f"llmd-lite SIM cluster ready ({args.mode}, {len(configs)} workers):")
    print(f"  Proxy : {cluster.proxy_url}")
    print(f"  EPP   : {cluster.epp_url}")
    for pid, (_, srv) in cluster.workers.items():
        print(f"  Worker: {pid} -> {srv.url}")
    sys.stdout.flush()
    try:
        await asyncio.Event().wait()
    finally:
        await cluster.stop()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="llmd-lite", description="From-scratch llm-d serving stack")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # worker
    p_w = sub.add_parser("worker", help="Run a single Worker server (--backend sim or mlx)")
    p_w.add_argument("--backend", choices=["sim", "mlx"], default="sim")
    p_w.add_argument("--pod-id", default="worker-0")
    p_w.add_argument("--role", choices=["monolithic", "prefill", "decode", "wide_ep"], default="monolithic")
    p_w.add_argument("--gpu", choices=["h100_sxm", "l40s", "a100_80g", "m4_pro"], default="h100_sxm")
    p_w.add_argument("--tp-size", type=int, default=1)
    p_w.add_argument("--revision", default="v1")
    p_w.add_argument("--transport", choices=["rdma", "tcp", "mlx_local"], default="rdma")
    p_w.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    p_w.add_argument("--gpu-blocks", type=int, default=None)
    p_w.add_argument("--cpu-blocks", type=int, default=None)
    p_w.add_argument("--time-scale", type=float, default=1.0)
    p_w.add_argument("--host", default="0.0.0.0")
    p_w.add_argument("--advertise-host", default="127.0.0.1")
    p_w.add_argument("--port", type=int, default=8001)
    p_w.add_argument("--zmq-port", type=int, default=0)

    # sidecar
    p_sc = sub.add_parser("sidecar", help="Run a Decode Pod Routing Sidecar")
    p_sc.add_argument("--decode-pod-id", required=True)
    p_sc.add_argument("--decode-url", required=True)
    p_sc.add_argument("--host", default="0.0.0.0")
    p_sc.add_argument("--port", type=int, default=8101)

    # epp
    p_epp = sub.add_parser("epp", help="Run the Endpoint Picker (EPP) RPC server (ext_proc-inspired, HTTP)")
    p_epp.add_argument("--mode", choices=["monolithic", "pd_disagg"], default="monolithic")
    p_epp.add_argument("--pods-json", default="[]", help="JSON list of PodSpec dicts to pre-register")
    p_epp.add_argument(
        "--tokenizer",
        default=None,
        help="HF tokenizer id (must match the workers' model; omit for the simulator backend)",
    )
    p_epp.add_argument("--host", default="0.0.0.0")
    p_epp.add_argument("--port", type=int, default=8090)

    # proxy
    p_prx = sub.add_parser("proxy", help="Run the L7 HTTP/SSE Proxy")
    p_prx.add_argument("--epp-url", default="http://127.0.0.1:8090")
    p_prx.add_argument("--host", default="0.0.0.0")
    p_prx.add_argument("--port", type=int, default=8080)

    # demo
    p_demo = sub.add_parser("demo", help="Launch a complete local llmd-lite cluster")
    p_demo.add_argument("--backend", choices=["sim", "mlx"], default="sim")
    p_demo.add_argument("--mode", choices=["monolithic", "pd_disagg"], default="monolithic")
    p_demo.add_argument("--workers", type=int, default=4)
    p_demo.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    p_demo.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="sim only: wall seconds per simulated second (1.0 keeps proxy timings in sim units)",
    )
    p_demo.add_argument("--proxy-port", type=int, default=8080)
    p_demo.add_argument("--epp-port", type=int, default=8090)

    args = parser.parse_args(argv)

    if args.cmd == "worker":
        engine = _build_worker_engine(args)
        app = create_worker_app(engine)
        uvicorn.run(app, host=args.host, port=args.port)
    elif args.cmd == "sidecar":
        sc = RoutingSidecar(decode_pod_id=args.decode_pod_id, local_decode_url=args.decode_url)
        uvicorn.run(create_sidecar_app(sc), host=args.host, port=args.port)
    elif args.cmd == "epp":
        picker = EndpointPicker(
            routing_mode=RoutingMode(args.mode), prompt_processor=_epp_prompt_processor(args.tokenizer)
        )
        for raw_pod in json.loads(args.pods_json):
            picker.register_pod(PodSpec.model_validate(raw_pod))
        app = create_epp_app(picker)

        @app.on_event("startup")
        async def _start() -> None:
            picker.start()

        @app.on_event("shutdown")
        async def _stop() -> None:
            await picker.stop()

        uvicorn.run(app, host=args.host, port=args.port)
    elif args.cmd == "proxy":
        proxy = InferenceProxy(epp_url=args.epp_url)
        uvicorn.run(create_proxy_app(proxy), host=args.host, port=args.port)
    elif args.cmd == "demo":
        asyncio.run(_run_demo(args))


if __name__ == "__main__":
    main()
