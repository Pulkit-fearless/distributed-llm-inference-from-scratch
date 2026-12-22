"""Milestone 1 & 2: Decoupled L7 HTTP/SSE Proxy with Trust Boundary Enforcement.

First principles:
1. Why decouple the L7 Proxy from the EPP?
   - The Proxy handles raw HTTP/TLS, SSE streaming pass-through, auth, and security headers.
   - The EPP holds global cluster state (KV index, metrics, flow control queues, predictor).
   - They communicate over an `ext-proc`-style RPC on BOTH request arrival (to get routing
     decision / flow control admission) AND response completion (to release flow-control slots
     and feed real observed TTFT/TPOT back to the online latency predictor).
2. Trust Boundary (Milestone 2):
   - External clients MUST NOT be allowed to inject `x-llm-d-inference-objective: critical`
     or spoof another tenant's `x-llm-d-inference-fairness-id`.
   - The Proxy explicitly strips all `TRUST_BOUNDARY_HEADERS` from untrusted client requests
     and injects verified headers derived strictly from the authenticated API key (`TenantRegistry`).
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from llmd_lite.protocol.hashing import estimate_tokens
from llmd_lite.protocol.types import (
    HEADER_FAIRNESS_ID,
    HEADER_MODEL_REVISION,
    HEADER_OBJECTIVE,
    HEADER_REQUEST_ID,
    HEADER_SESSION_ID,
    TRUST_BOUNDARY_HEADERS,
    BatchCreateRequest,
    ExtProcRequestArrival,
    ExtProcResponseComplete,
    ExtProcRouteDecision,
    RouteAction,
)


@dataclass(frozen=True)
class TenantPolicy:
    fairness_id: str
    objective: str = "standard"  # "critical" | "standard" | "batch"
    slo_ttft_ms: float = 200.0
    slo_tpot_ms: float = 30.0


class TenantRegistry:
    """Trusted API-key -> TenantPolicy table enforced at the L7 Proxy boundary."""

    def __init__(self, policies: dict[str, TenantPolicy] | None = None) -> None:
        self._policies: dict[str, TenantPolicy] = dict(
            policies
            or {
                "sk-critical": TenantPolicy(
                    fairness_id="tenant-critical",
                    objective="critical",
                    slo_ttft_ms=120.0,
                    slo_tpot_ms=20.0,
                ),
                "sk-standard": TenantPolicy(
                    fairness_id="tenant-standard",
                    objective="standard",
                    slo_ttft_ms=250.0,
                    slo_tpot_ms=35.0,
                ),
                "sk-batch": TenantPolicy(
                    fairness_id="tenant-batch",
                    objective="batch",
                    slo_ttft_ms=2000.0,
                    slo_tpot_ms=100.0,
                ),
            }
        )
        self.default_policy = TenantPolicy(
            fairness_id="anonymous",
            objective="standard",
            slo_ttft_ms=300.0,
            slo_tpot_ms=40.0,
        )

    def register(self, api_key: str, policy: TenantPolicy) -> None:
        self._policies[api_key] = policy

    def resolve(self, authorization_header: str | None) -> TenantPolicy:
        if not authorization_header:
            return self.default_policy
        token = authorization_header.strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        return self._policies.get(token, self.default_policy)


class InferenceProxy:
    """Stateless L7 HTTP/SSE Proxy calling EPP `ext-proc` on arrival and completion."""

    def __init__(
        self,
        *,
        epp_url: str,
        tenant_registry: TenantRegistry | None = None,
        timeout_s: float = 120.0,
        trust_internal_caller_token: str | None = None,
    ) -> None:
        self.epp_url = epp_url.rstrip("/")
        self.tenant_registry = tenant_registry or TenantRegistry()
        self.timeout_s = timeout_s
        # Optional shared secret for trusted internal subsystems (e.g., BatchProcessor)
        self.trust_internal_caller_token = trust_internal_caller_token
        self.stripped_spoofed_headers = 0
        self.total_requests = 0
        self.total_shed = 0

    def sanitize_and_inject_headers(
        self,
        raw_headers: dict[str, str],
    ) -> tuple[dict[str, str], TenantPolicy]:
        """Strip untrusted internal headers and inject verified tenant policy headers."""
        lower = {k.lower(): v for k, v in raw_headers.items()}
        is_trusted_internal = (
            self.trust_internal_caller_token is not None
            and lower.get("x-llmd-internal-token") == self.trust_internal_caller_token
        )

        # Detect and strip spoofing attempts from untrusted external callers
        sanitized: dict[str, str] = {}
        for k, v in lower.items():
            if k in TRUST_BOUNDARY_HEADERS and not is_trusted_internal:
                self.stripped_spoofed_headers += 1
                continue
            sanitized[k] = v

        policy = self.tenant_registry.resolve(lower.get("authorization"))
        if is_trusted_internal:
            # Trusted internal service (like Gated Batch Processor) can tag objective/fairness
            effective_obj = sanitized.get(HEADER_OBJECTIVE, policy.objective)
            effective_fair = sanitized.get(HEADER_FAIRNESS_ID, policy.fairness_id)
            policy = TenantPolicy(
                fairness_id=effective_fair,
                objective=effective_obj,
                slo_ttft_ms=policy.slo_ttft_ms,
                slo_tpot_ms=policy.slo_tpot_ms,
            )

        sanitized[HEADER_OBJECTIVE] = policy.objective
        sanitized[HEADER_FAIRNESS_ID] = policy.fairness_id
        return sanitized, policy

    async def _call_epp_request(self, arrival: ExtProcRequestArrival) -> ExtProcRouteDecision:
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(
                f"{self.epp_url}/ext-proc/request",
                json=arrival.model_dump(),
            )
            if resp.status_code != 200:
                raise HTTPException(status_code=502, detail=f"EPP error: {resp.text}")
            return ExtProcRouteDecision.model_validate(resp.json())

    async def _call_epp_response(self, completion: ExtProcResponseComplete) -> None:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(
                    f"{self.epp_url}/ext-proc/response",
                    json=completion.model_dump(),
                )
        except Exception:
            pass

    @staticmethod
    def _extract_prompt(endpoint_path: str, payload: dict[str, Any]) -> str:
        if endpoint_path.endswith("/chat/completions"):
            msgs = payload.get("messages", [])
            parts = [f"<|{m.get('role', 'user')}|>\n{m.get('content', '')}" for m in msgs]
            parts.append("<|assistant|>\n")
            return "\n".join(parts)
        return str(payload.get("prompt", ""))

    async def handle_inference(
        self,
        endpoint_path: str,
        payload: dict[str, Any],
        raw_headers: dict[str, str],
    ) -> Any:
        self.total_requests += 1
        sanitized_headers, policy = self.sanitize_and_inject_headers(raw_headers)
        request_id = sanitized_headers.get(HEADER_REQUEST_ID) or f"req-{uuid.uuid4().hex[:12]}"
        prompt = self._extract_prompt(endpoint_path, payload)

        arrival = ExtProcRequestArrival(
            request_id=request_id,
            model=str(payload.get("model", "Qwen2.5-1.5B-Instruct")),
            prompt=prompt,
            max_tokens=int(payload.get("max_tokens", 64)),
            objective=policy.objective,
            fairness_id=policy.fairness_id,
            session_id=sanitized_headers.get(HEADER_SESSION_ID),
            model_revision=sanitized_headers.get(HEADER_MODEL_REVISION),
            target_slo_ttft_ms=policy.slo_ttft_ms,
            target_slo_tpot_ms=policy.slo_tpot_ms,
            target_experts=list(payload.get("target_experts", [])),
        )

        # 1. ext-proc Request Phase
        decision = await self._call_epp_request(arrival)
        if decision.action == RouteAction.SHED or not decision.target_url:
            self.total_shed += 1
            return JSONResponse(
                status_code=decision.http_status or 429,
                content={
                    "error": {
                        "message": decision.reason or "Request shed by flow control",
                        "type": "rate_limit_or_overload",
                        "request_id": request_id,
                    }
                },
                headers={
                    HEADER_REQUEST_ID: request_id,
                    HEADER_OBJECTIVE: policy.objective,
                    HEADER_FAIRNESS_ID: policy.fairness_id,
                },
            )

        # Prepare downstream payload & headers (injecting EPP routing directives)
        downstream_payload = dict(payload)
        downstream_payload["request_id"] = request_id
        if decision.p2p_source_url and decision.p2p_block_hashes:
            downstream_payload["p2p_source_url"] = decision.p2p_source_url
            downstream_payload["p2p_block_hashes"] = decision.p2p_block_hashes
        if decision.dp_rank_hint is not None:
            downstream_payload["dp_rank_hint"] = decision.dp_rank_hint

        downstream_headers = {
            HEADER_REQUEST_ID: request_id,
            HEADER_OBJECTIVE: policy.objective,
            HEADER_FAIRNESS_ID: policy.fairness_id,
            **decision.routing_headers,
        }

        target_endpoint = f"{decision.target_url.rstrip('/')}{endpoint_path}"
        is_stream = bool(payload.get("stream", False))
        t_start = time.perf_counter()
        prompt_tokens_est = max(1, estimate_tokens(prompt))
        selected_pod = decision.selected_pod_id or decision.decode_pod_id or "unknown"

        # 2a. Non-streaming path
        if not is_stream:
            status_code = 500
            data: dict[str, Any] = {}
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    resp = await client.post(
                        target_endpoint,
                        json=downstream_payload,
                        headers=downstream_headers,
                    )
                    status_code = resp.status_code
                    data = resp.json()
            finally:
                total_ms = (time.perf_counter() - t_start) * 1000.0
                meta = data.get("llmd_meta", {}) if isinstance(data, dict) else {}
                usage = data.get("usage", {}) if isinstance(data, dict) else {}
                await self._call_epp_response(
                    ExtProcResponseComplete(
                        request_id=request_id,
                        pod_id=selected_pod,
                        prefill_pod_id=decision.prefill_pod_id,
                        prompt_tokens=int(usage.get("prompt_tokens", prompt_tokens_est)),
                        output_tokens=int(usage.get("completion_tokens", 0)),
                        uncached_prompt_tokens=int(meta.get("uncached_prompt_tokens", 0)),
                        prefix_hit_ratio=float(
                            meta.get("prefix_hit_ratio", decision.prefix_hit_ratio)
                        ),
                        ttft_ms=float(meta.get("ttft_ms", total_ms)),
                        tpot_ms=float(meta.get("tpot_ms", 0.0)),
                        total_latency_ms=total_ms,
                        status_code=status_code,
                    )
                )

            response_headers = {
                HEADER_REQUEST_ID: request_id,
                HEADER_OBJECTIVE: policy.objective,
                HEADER_FAIRNESS_ID: policy.fairness_id,
                "x-llmd-selected-pod": selected_pod,
                "x-llmd-queue-wait-ms": f"{decision.queue_wait_ms:.2f}",
            }
            if decision.prefill_pod_id:
                response_headers["x-llmd-prefill-pod"] = decision.prefill_pod_id
            if decision.skip_prefill:
                response_headers["x-llmd-skip-prefill"] = "true"
            return JSONResponse(content=data, status_code=status_code, headers=response_headers)

        # 2b. Real SSE Streaming pass-through path + ext-proc Response Phase on stream end
        async def _sse_stream() -> AsyncIterator[bytes]:
            observed_ttft = 0.0
            observed_tpot = 0.0
            observed_prompt_tokens = prompt_tokens_est
            observed_uncached = 0
            observed_hit = decision.prefix_hit_ratio
            chunks_seen = 0
            status_code = 200
            try:
                async with (
                    httpx.AsyncClient(timeout=self.timeout_s) as client,
                    client.stream(
                        "POST",
                        target_endpoint,
                        json=downstream_payload,
                        headers=downstream_headers,
                    ) as resp,
                ):
                        status_code = resp.status_code
                        async for line in resp.aiter_lines():
                            if not line:
                                yield b"\n"
                                continue
                            if line.startswith("data: ") and line != "data: [DONE]":
                                try:
                                    evt = json.loads(line[6:])
                                    meta = evt.get("llmd_meta")
                                    if isinstance(meta, dict):
                                        observed_ttft = float(meta.get("ttft_ms", observed_ttft))
                                        observed_tpot = float(meta.get("tpot_ms", observed_tpot))
                                        observed_prompt_tokens = int(
                                            meta.get("prompt_tokens", observed_prompt_tokens)
                                        )
                                        observed_uncached = int(
                                            meta.get("uncached_prompt_tokens", observed_uncached)
                                        )
                                        observed_hit = float(
                                            meta.get("prefix_hit_ratio", observed_hit)
                                        )
                                    chunks_seen += 1
                                except Exception:
                                    pass
                            yield (line + "\n").encode("utf-8")
            finally:
                total_ms = (time.perf_counter() - t_start) * 1000.0
                await self._call_epp_response(
                    ExtProcResponseComplete(
                        request_id=request_id,
                        pod_id=selected_pod,
                        prefill_pod_id=decision.prefill_pod_id,
                        prompt_tokens=observed_prompt_tokens,
                        output_tokens=chunks_seen,
                        uncached_prompt_tokens=observed_uncached,
                        prefix_hit_ratio=observed_hit,
                        ttft_ms=observed_ttft or total_ms,
                        tpot_ms=observed_tpot,
                        total_latency_ms=total_ms,
                        status_code=status_code,
                    )
                )

        stream_headers = {
            HEADER_REQUEST_ID: request_id,
            HEADER_OBJECTIVE: policy.objective,
            HEADER_FAIRNESS_ID: policy.fairness_id,
            "x-llmd-selected-pod": selected_pod,
        }
        if decision.prefill_pod_id:
            stream_headers["x-llmd-prefill-pod"] = decision.prefill_pod_id
        return StreamingResponse(
            _sse_stream(), media_type="text/event-stream", headers=stream_headers
        )


def create_proxy_app(proxy: InferenceProxy, *, batch_processor: Any = None) -> FastAPI:
    app = FastAPI(title="llmd-lite L7 Inference Proxy")
    app.state.proxy = proxy

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "total_requests": proxy.total_requests,
            "total_shed": proxy.total_shed,
            "stripped_spoofed_headers": proxy.stripped_spoofed_headers,
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": "Qwen2.5-1.5B-Instruct", "object": "model", "owned_by": "llmd-lite"}],
        }

    @app.post("/v1/completions")
    async def completions(request: Request) -> Any:
        body = await request.json()
        return await proxy.handle_inference("/v1/completions", body, dict(request.headers))

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        body = await request.json()
        return await proxy.handle_inference("/v1/chat/completions", body, dict(request.headers))

    if batch_processor is not None:
        @app.post("/v1/batches")
        async def create_batch(req: BatchCreateRequest) -> dict[str, Any]:
            job = await batch_processor.submit_batch(req)
            return job.model_dump()

        @app.get("/v1/batches/{batch_id}")
        async def get_batch(batch_id: str) -> dict[str, Any]:
            job = batch_processor.get_batch(batch_id)
            if job is None:
                raise HTTPException(status_code=404, detail=f"batch {batch_id} not found")
            return job.model_dump()

        @app.post("/v1/batches/{batch_id}/cancel")
        async def cancel_batch(batch_id: str) -> dict[str, Any]:
            job = batch_processor.cancel_batch(batch_id)
            if job is None:
                raise HTTPException(status_code=404, detail=f"batch {batch_id} not found")
            return job.model_dump()

    return app
