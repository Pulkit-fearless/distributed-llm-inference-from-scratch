"""L7 HTTP/SSE proxy with trust-boundary enforcement and client-perceived latency measurement.

First principles:
1. Decoupling: the proxy owns HTTP/TLS/auth/SSE; the EPP owns cluster state. They talk over
   two RPCs (`/epp/request` on arrival, `/epp/response` on completion). Real gateways use
   Envoy ext_proc (one bidirectional gRPC stream per request); here completion is a separate
   call, so it is retried, shielded from client cancellation, and backed by a lease TTL in the
   EPP in case it is still lost.
2. Trust boundary: router-owned headers (objective, fairness id, rollout revision, P/D and P2P
   routing headers) are stripped from untrusted callers and re-derived from the API key. The
   session id stays client-supplied but is namespaced by tenant (`<fairness_id>:<session>`).
3. Measurement where the client sees it: the proxy always streams from the backend and
   timestamps tokens itself. `e2e_ttft` = proxy arrival -> first token (includes EPP queueing,
   P/D phase 1 and the KV transfer); `dispatch_ttft` = routing decision -> first token (what
   the chosen pod is responsible for; used to train the latency predictor); `tpot` =
   (last - first) / (n - 1). Non-streaming clients get the stream reassembled into one JSON.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from llmd_lite.protocol.types import (
    HEADER_FAIRNESS_ID,
    HEADER_FLOW_QUEUE_DURATION_MS,
    HEADER_MODEL_REVISION,
    HEADER_OBJECTIVE,
    HEADER_REQUEST_ID,
    HEADER_SESSION_ID,
    HEADER_SLO_TPOT_MS,
    HEADER_SLO_TTFT_MS,
    TRUST_BOUNDARY_HEADERS,
    BatchCreateRequest,
    ChatMessage,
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
                "sk-critical": TenantPolicy("tenant-critical", "critical", 120.0, 20.0),
                "sk-standard": TenantPolicy("tenant-standard", "standard", 250.0, 35.0),
                "sk-batch": TenantPolicy("tenant-batch", "batch", 2000.0, 100.0),
            }
        )
        self.default_policy = TenantPolicy("anonymous", "standard", 300.0, 40.0)

    def register(self, api_key: str, policy: TenantPolicy) -> None:
        self._policies[api_key] = policy

    def resolve(self, authorization_header: str | None) -> TenantPolicy:
        if not authorization_header:
            return self.default_policy
        token = authorization_header.strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        return self._policies.get(token, self.default_policy)


@dataclass
class _Timing:
    arrival: float
    dispatch: float = 0.0
    first: float | None = None
    last: float | None = None
    tokens: int = 0
    status: int = 200
    meta: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    text: list[str] = field(default_factory=list)

    def ms(self, a: float | None, b: float | None) -> float:
        return (b - a) * 1000.0 if a is not None and b is not None else 0.0

    @property
    def tpot_ms(self) -> float:
        return self.ms(self.first, self.last) / (self.tokens - 1) if self.tokens > 1 else 0.0


def _float_header(headers: dict[str, str], key: str) -> float | None:
    try:
        v = float(headers[key])
        return v if v > 0 else None
    except (KeyError, ValueError):
        return None


class InferenceProxy:
    """Stateless L7 HTTP/SSE proxy calling the EPP on arrival and on completion."""

    def __init__(
        self,
        *,
        epp_url: str,
        tenant_registry: TenantRegistry | None = None,
        timeout_s: float = 120.0,
        trust_internal_caller_token: str | None = None,
        release_retries: int = 3,
    ) -> None:
        self.epp_url = epp_url.rstrip("/")
        self.tenant_registry = tenant_registry or TenantRegistry()
        self.timeout_s = timeout_s
        self.trust_internal_caller_token = trust_internal_caller_token
        self.release_retries = max(1, release_retries)
        self._client: httpx.AsyncClient | None = None
        self.stripped_spoofed_headers = 0
        self.total_requests = 0
        self.total_shed = 0
        self.release_failures = 0

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout_s, limits=httpx.Limits(max_connections=1000, max_keepalive_connections=200)
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def sanitize_and_inject_headers(
        self, raw_headers: dict[str, str]
    ) -> tuple[dict[str, str], TenantPolicy]:
        """Strip untrusted router-owned headers and inject verified tenant headers."""
        lower = {k.lower(): v for k, v in raw_headers.items()}
        is_trusted_internal = (
            self.trust_internal_caller_token is not None
            and lower.get("x-llmd-internal-token") == self.trust_internal_caller_token
        )
        sanitized: dict[str, str] = {}
        for k, v in lower.items():
            if k in TRUST_BOUNDARY_HEADERS and not is_trusted_internal:
                self.stripped_spoofed_headers += 1
                continue
            sanitized[k] = v

        policy = self.tenant_registry.resolve(lower.get("authorization"))
        if is_trusted_internal:
            policy = TenantPolicy(
                fairness_id=sanitized.get(HEADER_FAIRNESS_ID, policy.fairness_id),
                objective=sanitized.get(HEADER_OBJECTIVE, policy.objective),
                slo_ttft_ms=policy.slo_ttft_ms,
                slo_tpot_ms=policy.slo_tpot_ms,
            )
        sanitized[HEADER_OBJECTIVE] = policy.objective
        sanitized[HEADER_FAIRNESS_ID] = policy.fairness_id
        if sanitized.get(HEADER_SESSION_ID):
            sanitized[HEADER_SESSION_ID] = f"{policy.fairness_id}:{sanitized[HEADER_SESSION_ID]}"
        return sanitized, policy

    async def _call_epp_request(self, arrival: ExtProcRequestArrival) -> ExtProcRouteDecision:
        try:
            resp = await self.client.post(f"{self.epp_url}/epp/request", json=arrival.model_dump())
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"EPP unreachable: {exc}") from exc
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"EPP error: {resp.text}")
        return ExtProcRouteDecision.model_validate(resp.json())

    async def _send_completion(self, completion: ExtProcResponseComplete) -> bool:
        body = completion.model_dump()
        for attempt in range(self.release_retries):
            try:
                resp = await self.client.post(f"{self.epp_url}/epp/response", json=body, timeout=5.0)
                if resp.status_code == 200:
                    return True
            except Exception:
                pass
            await asyncio.sleep(0.05 * (2**attempt))
        self.release_failures += 1  # the EPP's lease TTL reclaims the slot
        return False

    async def _call_epp_response(self, completion: ExtProcResponseComplete) -> None:
        # Shielded: a client disconnect must not cancel the release.
        await asyncio.shield(asyncio.ensure_future(self._send_completion(completion)))

    def _completion(self, request_id: str, decision: ExtProcRouteDecision, t: _Timing, error: str | None) -> ExtProcResponseComplete:
        usage = t.usage
        return ExtProcResponseComplete(
            request_id=request_id,
            pod_id=decision.selected_pod_id or decision.decode_pod_id or "unknown",
            prefill_pod_id=decision.prefill_pod_id,
            prompt_tokens=int(usage.get("prompt_tokens", t.meta.get("prompt_tokens", 0))),
            output_tokens=t.tokens,
            uncached_prompt_tokens=int(t.meta.get("uncached_prompt_tokens", 0)),
            prefix_hit_ratio=float(t.meta.get("prefix_hit_ratio", decision.prefix_hit_ratio)),
            e2e_ttft_ms=t.ms(t.arrival, t.first),
            dispatch_ttft_ms=t.ms(t.dispatch, t.first),
            tpot_ms=t.tpot_ms,
            total_latency_ms=t.ms(t.arrival, time.perf_counter()),
            status_code=t.status,
            error=error,
        )

    @staticmethod
    def _record_event(t: _Timing, evt: dict[str, Any], chat: bool) -> None:
        now = time.perf_counter()
        choices = evt.get("choices") or []
        if choices:
            t.tokens += 1
            if t.first is None:
                t.first = now
            t.last = now
            c = choices[0]
            piece = (c.get("delta") or {}).get("content") if chat else c.get("text")
            if piece:
                t.text.append(piece)
        if isinstance(evt.get("llmd_meta"), dict):
            t.meta.update(evt["llmd_meta"])
        if isinstance(evt.get("usage"), dict):
            t.usage = evt["usage"]

    async def handle_inference(
        self, endpoint_path: str, payload: dict[str, Any], raw_headers: dict[str, str]
    ) -> Any:
        self.total_requests += 1
        timing = _Timing(arrival=time.perf_counter())
        sanitized, policy = self.sanitize_and_inject_headers(raw_headers)
        request_id = sanitized.get(HEADER_REQUEST_ID) or f"req-{uuid.uuid4().hex[:12]}"
        chat = endpoint_path.endswith("/chat/completions")
        arrival = ExtProcRequestArrival(
            request_id=request_id,
            model=str(payload.get("model", "Qwen2.5-1.5B-Instruct")),
            prompt="" if chat else str(payload.get("prompt", "")),
            messages=[ChatMessage(**m) for m in payload.get("messages", [])] if chat else None,
            max_tokens=int(payload.get("max_tokens", 64)),
            objective=policy.objective,
            fairness_id=policy.fairness_id,
            session_id=sanitized.get(HEADER_SESSION_ID),
            model_revision=sanitized.get(HEADER_MODEL_REVISION),
            target_slo_ttft_ms=_float_header(sanitized, HEADER_SLO_TTFT_MS) or policy.slo_ttft_ms,
            target_slo_tpot_ms=_float_header(sanitized, HEADER_SLO_TPOT_MS) or policy.slo_tpot_ms,
        )

        decision = await self._call_epp_request(arrival)
        base_headers = {
            HEADER_REQUEST_ID: request_id,
            HEADER_OBJECTIVE: policy.objective,
            HEADER_FAIRNESS_ID: policy.fairness_id,
            HEADER_FLOW_QUEUE_DURATION_MS: str(int(decision.queue_wait_ms)),
        }
        if decision.action == RouteAction.SHED or not decision.target_url:
            self.total_shed += 1
            return JSONResponse(
                status_code=decision.http_status or 429,
                content={"error": {"message": decision.reason or "shed", "type": "overloaded", "request_id": request_id}},
                headers=base_headers,
            )

        timing.dispatch = time.perf_counter()
        downstream_payload = dict(payload, request_id=request_id, stream=True)
        if decision.p2p_source_url and decision.p2p_block_hashes:
            downstream_payload["p2p_source_url"] = decision.p2p_source_url
            downstream_payload["p2p_block_hashes"] = decision.p2p_block_hashes
        if decision.dp_rank_hint is not None:
            downstream_payload["dp_rank_hint"] = decision.dp_rank_hint
        downstream_headers = {**base_headers, **decision.routing_headers}
        selected_pod = decision.selected_pod_id or decision.decode_pod_id or "unknown"
        resp_headers = {**base_headers, "x-llmd-selected-pod": selected_pod}
        if decision.prefill_pod_id:
            resp_headers["x-llmd-prefill-pod"] = decision.prefill_pod_id
        if decision.skip_prefill:
            resp_headers["x-llmd-skip-prefill"] = "true"

        target = f"{decision.target_url.rstrip('/')}{endpoint_path}"
        try:
            resp = await self.client.send(
                self.client.build_request("POST", target, json=downstream_payload, headers=downstream_headers),
                stream=True,
            )
        except httpx.HTTPError as exc:
            timing.status = 502
            await self._call_epp_response(self._completion(request_id, decision, timing, str(exc)))
            return JSONResponse(status_code=502, content={"error": {"message": f"backend unreachable: {exc}"}}, headers=resp_headers)
        if resp.status_code != 200:
            body = await resp.aread()
            await resp.aclose()
            timing.status = resp.status_code
            await self._call_epp_response(self._completion(request_id, decision, timing, body.decode(errors="replace")))
            return Response(content=body, status_code=resp.status_code, headers=resp_headers, media_type="application/json")

        async def _events() -> AsyncIterator[str]:
            error: str | None = None
            try:
                async for line in resp.aiter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        with contextlib.suppress(json.JSONDecodeError):
                            self._record_event(timing, json.loads(line[6:]), chat)
                    yield line
            except BaseException as exc:
                timing.status = 500 if timing.status == 200 else timing.status
                error = repr(exc)
                raise
            finally:
                await resp.aclose()
                await self._call_epp_response(self._completion(request_id, decision, timing, error))

        def _timing_meta() -> dict[str, float]:
            return {
                "e2e_ttft_ms": round(timing.ms(timing.arrival, timing.first), 3),
                "dispatch_ttft_ms": round(timing.ms(timing.dispatch, timing.first), 3),
                "tpot_ms": round(timing.tpot_ms, 3),
                "queue_wait_ms": round(decision.queue_wait_ms, 3),
            }

        if payload.get("stream", False):
            async def _sse() -> AsyncIterator[bytes]:
                async for line in _events():
                    yield (line + "\n").encode()

            return StreamingResponse(_sse(), media_type="text/event-stream", headers=resp_headers)

        async for _ in _events():
            pass
        text = "".join(timing.text)
        model = str(payload.get("model", "Qwen2.5-1.5B-Instruct"))
        usage = timing.usage or {"prompt_tokens": 0, "completion_tokens": timing.tokens, "total_tokens": timing.tokens}
        choice: dict[str, Any] = (
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
            if chat
            else {"index": 0, "text": text, "finish_reason": "stop"}
        )
        body_json = {
            "id": request_id,
            "object": "chat.completion" if chat else "text_completion",
            "created": int(time.time()),
            "model": model,
            "choices": [choice],
            "usage": usage,
            "llmd_meta": timing.meta,
            "llmd_timing": _timing_meta(),
        }
        return JSONResponse(content=body_json, status_code=timing.status, headers=resp_headers)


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
            "release_failures": proxy.release_failures,
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": "Qwen2.5-1.5B-Instruct", "object": "model", "owned_by": "llmd-lite"}]}

    @app.post("/v1/completions")
    async def completions(request: Request) -> Any:
        return await proxy.handle_inference("/v1/completions", await request.json(), dict(request.headers))

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        return await proxy.handle_inference("/v1/chat/completions", await request.json(), dict(request.headers))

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
