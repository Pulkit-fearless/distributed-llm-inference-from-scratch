"""Abstract WorkerEngine contract and shared OpenAI + Prometheus HTTP WorkerServer.

Both `--backend sim` (roofline iteration-level simulator) and `--backend mlx` (live Apple
Silicon Metal via mlx-lm) implement `WorkerEngine` and are served through `create_worker_app`.
Chat requests are rendered with the engine's own `PromptProcessor`, i.e. the same code path
(and, for MLX, the same HF chat template + tokenizer) the EPP uses for prefix hashing.
"""

from __future__ import annotations

import json
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from llmd_lite.protocol.prompt import PromptProcessor
from llmd_lite.protocol.types import (
    ChatCompletionRequest,
    CompletionRequest,
    KVSnapshot,
    KVTransferParams,
    PodMetrics,
    PodSpec,
)


@dataclass
class TokenChunk:
    text: str
    token_index: int
    is_first: bool = False
    is_final: bool = False
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    prompt_tokens: int = 0
    uncached_prompt_tokens: int = 0
    prefix_hit_ratio: float = 0.0
    kv_transfer_params: KVTransferParams | None = None
    token_id: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class KVPullRequest(BaseModel):
    block_hashes: list[str]
    requesting_pod_id: str


class KVPullResponse(BaseModel):
    source_pod_id: str
    found_blocks: list[str]
    tier_by_block: dict[str, str]
    transfer_bytes: int
    serialized_payload: str | None = None


class KVTransferFetchRequest(BaseModel):
    transfer_id: str
    decode_pod_id: str


class WorkerEngine(ABC):
    """Pluggable worker backend interface (Sim or MLX)."""

    spec: PodSpec
    prompt_processor: PromptProcessor

    @abstractmethod
    async def generate_stream(self, req: CompletionRequest) -> AsyncIterator[TokenChunk]:
        """Stream generated token chunks (also handles P/D Phase 1 & Phase 2)."""
        if False:  # pragma: no cover
            yield TokenChunk(text="", token_index=0)

    @abstractmethod
    def get_metrics(self) -> PodMetrics:
        """Current runtime metrics for Prometheus scraping."""

    @abstractmethod
    def handle_kv_pull(self, block_hashes: list[str]) -> KVPullResponse:
        """Serve cached CPU/GPU blocks to a peer worker (Milestone 3 P2P sharing)."""

    @abstractmethod
    def fetch_kv_transfer(self, transfer_id: str) -> dict[str, Any] | None:
        """Serve P -> D KV transfer state stored during Phase 1 prefill."""

    @abstractmethod
    def evict_gpu_blocks(self, count: int) -> list[str]:
        """Force GPU LRU eviction (used in experiments & cache pressure tests)."""

    @abstractmethod
    def reset_cache(self) -> None:
        """Clear all GPU/CPU caches and emit AllBlocksCleared."""

    @abstractmethod
    def kv_snapshot(self) -> KVSnapshot:
        """Resident GPU/CPU block hashes + the KV-event seq they are consistent with."""

    @abstractmethod
    def close(self) -> None:
        """Release ZMQ sockets or model resources."""

    # Async entry points used by the HTTP app. Engines whose state lives on another thread
    # (MLX) override these to run on that thread instead of blocking the event loop.
    async def akv_snapshot(self) -> KVSnapshot:
        return self.kv_snapshot()

    async def ahandle_kv_pull(self, block_hashes: list[str]) -> KVPullResponse:
        return self.handle_kv_pull(block_hashes)

    async def aevict_gpu_blocks(self, count: int) -> list[str]:
        return self.evict_gpu_blocks(count)

    async def areset_cache(self) -> None:
        self.reset_cache()

    async def aclose(self) -> None:
        self.close()


def format_prometheus_metrics(spec: PodSpec, m: PodMetrics) -> str:
    """Render vLLM + llm-d compatible Prometheus exposition format."""
    labels = f'pod="{spec.pod_id}",role="{spec.role.value}",revision="{spec.model_revision}",gpu="{spec.gpu_profile.value}"'
    lines = [
        "# HELP vllm:num_requests_running Number of requests currently executing.",
        "# TYPE vllm:num_requests_running gauge",
        f"vllm:num_requests_running{{{labels}}} {m.num_requests_running}",
        "# HELP vllm:num_requests_waiting Number of requests waiting in local queue.",
        "# TYPE vllm:num_requests_waiting gauge",
        f"vllm:num_requests_waiting{{{labels}}} {m.num_requests_waiting}",
        "# HELP vllm:gpu_cache_usage_perc Fraction of GPU KV cache blocks in use (0..1).",
        "# TYPE vllm:gpu_cache_usage_perc gauge",
        f"vllm:gpu_cache_usage_perc{{{labels}}} {m.gpu_cache_usage_perc:.6f}",
        "# HELP vllm:cpu_cache_usage_perc Fraction of CPU offload KV blocks in use (0..1).",
        "# TYPE vllm:cpu_cache_usage_perc gauge",
        f"vllm:cpu_cache_usage_perc{{{labels}}} {m.cpu_cache_usage_perc:.6f}",
        "# HELP vllm:prefix_cache_hit_rate Rolling prefix cache hit ratio (0..1).",
        "# TYPE vllm:prefix_cache_hit_rate gauge",
        f"vllm:prefix_cache_hit_rate{{{labels}}} {m.prefix_cache_hit_rate:.6f}",
        "# HELP llmd:active_tokens Active in-flight prompt + context tokens.",
        "# TYPE llmd:active_tokens gauge",
        f"llmd:active_tokens{{{labels}}} {m.active_tokens}",
        "# HELP llmd:kv_events_seq Last KV event sequence number published.",
        "# TYPE llmd:kv_events_seq counter",
        f"llmd:kv_events_seq{{{labels}}} {m.kv_events_seq}",
        "# HELP llmd:avg_ttft_ms Rolling average TTFT in milliseconds.",
        "# TYPE llmd:avg_ttft_ms gauge",
        f"llmd:avg_ttft_ms{{{labels}}} {m.avg_ttft_ms:.3f}",
        "# HELP llmd:avg_tpot_ms Rolling average TPOT in milliseconds.",
        "# TYPE llmd:avg_tpot_ms gauge",
        f"llmd:avg_tpot_ms{{{labels}}} {m.avg_tpot_ms:.3f}",
        "# HELP llmd:p90_ttft_ms Rolling P90 TTFT in milliseconds.",
        "# TYPE llmd:p90_ttft_ms gauge",
        f"llmd:p90_ttft_ms{{{labels}}} {m.p90_ttft_ms:.3f}",
        "# HELP llmd:p90_tpot_ms Rolling P90 TPOT in milliseconds.",
        "# TYPE llmd:p90_tpot_ms gauge",
        f"llmd:p90_tpot_ms{{{labels}}} {m.p90_tpot_ms:.3f}",
        "# HELP llmd:total_completed Total completed requests.",
        "# TYPE llmd:total_completed counter",
        f"llmd:total_completed{{{labels}}} {m.total_completed}",
    ]
    for rank in m.dp_ranks:
        rlabels = f'{labels},dp_rank="{rank.dp_rank}"'
        lines.append(f"llmd:dp_rank_running{{{rlabels}}} {rank.active_requests}")
        lines.append(f"llmd:dp_rank_waiting{{{rlabels}}} {rank.waiting_requests}")
        lines.append(f"llmd:dp_rank_kv_usage{{{rlabels}}} {rank.kv_cache_usage:.6f}")
    return "\n".join(lines) + "\n"


def create_worker_app(engine: WorkerEngine) -> FastAPI:
    """Create the standardized OpenAI + Prometheus + KV-transfer FastAPI app for any backend."""
    app = FastAPI(title=f"llmd-lite worker ({engine.spec.pod_id})")
    app.state.engine = engine

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "pod_id": engine.spec.pod_id, "role": engine.spec.role.value}

    @app.get("/info")
    async def info() -> dict[str, Any]:
        return {
            "spec": engine.spec.model_dump(),
            "metrics": engine.get_metrics().model_dump(),
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics() -> str:
        return format_prometheus_metrics(engine.spec, engine.get_metrics())

    async def _run_completion(req: CompletionRequest, *, chat_format: bool = False) -> Any:
        comp_id = req.request_id or f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:
            async def sse_gen() -> AsyncIterator[str]:
                n_out = 0
                async for chunk in engine.generate_stream(req):
                    n_out += 1
                    if chat_format:
                        payload: dict[str, Any] = {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": chunk.text} if chunk.text else {},
                                    "finish_reason": "stop" if chunk.is_final else None,
                                }
                            ],
                        }
                    else:
                        payload = {
                            "id": comp_id,
                            "object": "text_completion",
                            "created": created,
                            "model": req.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": chunk.text,
                                    "finish_reason": "stop" if chunk.is_final else None,
                                }
                            ],
                        }
                    if chunk.is_final or chunk.is_first:
                        payload["llmd_meta"] = {
                            "pod_id": engine.spec.pod_id,
                            "ttft_ms": chunk.ttft_ms,
                            "tpot_ms": chunk.tpot_ms,
                            "prompt_tokens": chunk.prompt_tokens,
                            "uncached_prompt_tokens": chunk.uncached_prompt_tokens,
                            "prefix_hit_ratio": chunk.prefix_hit_ratio,
                            **chunk.metadata,
                        }
                    if chunk.is_final:
                        payload["usage"] = {
                            "prompt_tokens": chunk.prompt_tokens,
                            "completion_tokens": n_out,
                            "total_tokens": chunk.prompt_tokens + n_out,
                        }
                    if chunk.kv_transfer_params is not None:
                        payload["kv_transfer_params"] = chunk.kv_transfer_params.model_dump()
                    yield f"data: {json.dumps(payload)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse_gen(), media_type="text/event-stream")

        # Non-streaming response
        texts: list[str] = []
        last_chunk: TokenChunk | None = None
        async for chunk in engine.generate_stream(req):
            texts.append(chunk.text)
            last_chunk = chunk

        full_text = "".join(texts)
        meta = {}
        kv_params = None
        prompt_tokens = 0
        output_tokens = len(texts)
        if last_chunk is not None:
            prompt_tokens = last_chunk.prompt_tokens
            meta = {
                "pod_id": engine.spec.pod_id,
                "ttft_ms": last_chunk.ttft_ms,
                "tpot_ms": last_chunk.tpot_ms,
                "prompt_tokens": last_chunk.prompt_tokens,
                "uncached_prompt_tokens": last_chunk.uncached_prompt_tokens,
                "prefix_hit_ratio": last_chunk.prefix_hit_ratio,
                **last_chunk.metadata,
            }
            if last_chunk.kv_transfer_params is not None:
                kv_params = last_chunk.kv_transfer_params.model_dump()

        if chat_format:
            resp: dict[str, Any] = {
                "id": comp_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": full_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": output_tokens,
                    "total_tokens": prompt_tokens + output_tokens,
                },
                "llmd_meta": meta,
            }
        else:
            resp = {
                "id": comp_id,
                "object": "text_completion",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "text": full_text, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": output_tokens,
                    "total_tokens": prompt_tokens + output_tokens,
                },
                "llmd_meta": meta,
            }
        if kv_params is not None:
            resp["kv_transfer_params"] = kv_params
        return resp

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest) -> Any:
        return await _run_completion(req, chat_format=False)

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> Any:
        comp_req = CompletionRequest(
            model=req.model,
            prompt=engine.prompt_processor.render_chat(req.messages),
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            stream=req.stream,
            do_remote_decode=req.do_remote_decode,
            do_remote_prefill=req.do_remote_prefill,
            kv_transfer_params=req.kv_transfer_params,
            p2p_source_url=req.p2p_source_url,
            p2p_block_hashes=req.p2p_block_hashes,
            dp_rank_hint=req.dp_rank_hint,
            request_id=req.request_id,
        )
        return await _run_completion(comp_req, chat_format=True)

    @app.get("/kv/snapshot")
    async def kv_snapshot() -> KVSnapshot:
        return await engine.akv_snapshot()

    @app.post("/kv/pull")
    async def kv_pull(body: KVPullRequest) -> KVPullResponse:
        return await engine.ahandle_kv_pull(body.block_hashes)

    @app.post("/kv/transfer")
    async def kv_transfer(body: KVTransferFetchRequest) -> dict[str, Any]:
        payload = engine.fetch_kv_transfer(body.transfer_id)
        if payload is None:
            raise HTTPException(status_code=404, detail=f"transfer {body.transfer_id} not found")
        return payload

    @app.post("/admin/evict")
    async def admin_evict(count: int = 1) -> dict[str, Any]:
        evicted = await engine.aevict_gpu_blocks(count)
        return {"pod_id": engine.spec.pod_id, "evicted": evicted}

    @app.post("/admin/reset")
    async def admin_reset() -> dict[str, Any]:
        await engine.areset_cache()
        return {"pod_id": engine.spec.pod_id, "status": "reset"}

    return app
