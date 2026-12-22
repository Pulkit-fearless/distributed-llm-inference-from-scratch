"""Decode-pod routing sidecar (mirrors llm-d-routing-sidecar's NIXL v2 flow).

First principles:
Why put the 2-phase P -> D coordinator in a **sidecar co-located with the Decode pod**
instead of inside the centralized L7 Proxy?
1. The L7 Proxy stays stateless and ultra-thin: it routes to one backend URL (`decode_sidecar_url`)
   and attaches one header (`x-llm-d-prefiller-host-port`).
2. When EPP's `DisaggDecider` skips prefill (header absent), the sidecar
   forwards directly to `localhost` Decode with near-zero latency.
3. When remote prefill IS needed, the sidecar executes:
   - Phase 1: `POST {prefill_url}/v1/...` with `max_tokens=1, stream=False, do_remote_decode=True`
   - Phase 2: `POST {local_decode_url}/v1/...` with `do_remote_prefill=True` and the returned
     `kv_transfer_params`, streaming SSE tokens back to the Proxy!
"""

from __future__ import annotations

from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from llmd_lite.protocol.types import HEADER_PREFILL_POD, HEADER_PREFILLER_HOST_PORT

_DEPRECATED_PREFILLER_HEADER = "x-prefiller-host-port"


class RoutingSidecar:
    """Co-located Decode sidecar executing 2-phase P -> D handoff."""

    def __init__(
        self,
        *,
        decode_pod_id: str,
        local_decode_url: str,
        timeout_s: float = 120.0,
    ) -> None:
        self.decode_pod_id = decode_pod_id
        self.local_decode_url = local_decode_url.rstrip("/")
        self.timeout_s = timeout_s
        self.disagg_requests = 0
        self.bypass_requests = 0
        self._client: httpx.AsyncClient | None = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout_s)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def handle_inference(
        self,
        endpoint_path: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> Any:
        prefill_url = headers.get(HEADER_PREFILLER_HOST_PORT) or headers.get(_DEPRECATED_PREFILLER_HEADER)
        prefill_pod_id = headers.get(HEADER_PREFILL_POD, "prefill-unknown")
        is_stream = bool(payload.get("stream", False))

        # Fast path: EPP's DisaggDecider bypassed remote prefill (D already has cache or short prompt)
        if not prefill_url:
            self.bypass_requests += 1
            return await self._forward_to_decode(endpoint_path, payload, stream=is_stream)

        # 2-Phase P -> D handoff
        self.disagg_requests += 1
        phase1_payload = dict(payload)
        phase1_payload["max_tokens"] = 1
        phase1_payload["stream"] = False
        phase1_payload["do_remote_decode"] = True
        phase1_payload["do_remote_prefill"] = False
        phase1_payload["kv_transfer_params"] = {
            "prefill_pod_id": prefill_pod_id,
            "prefill_url": prefill_url,
            "decode_pod_id": self.decode_pod_id,
        }

        p1_resp = await self.client.post(f"{prefill_url.rstrip('/')}{endpoint_path}", json=phase1_payload)
        if p1_resp.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"Phase 1 prefill failed ({p1_resp.status_code}): {p1_resp.text}",
            )
        p1_data = p1_resp.json()

        kv_transfer_params = p1_data.get("kv_transfer_params")
        if not kv_transfer_params:
            raise HTTPException(
                status_code=502,
                detail="Phase 1 prefill response missing kv_transfer_params",
            )

        # Phase 2: Invoke local Decode worker with remote KV transfer handle
        phase2_payload = dict(payload)
        phase2_payload["do_remote_decode"] = False
        phase2_payload["do_remote_prefill"] = True
        phase2_payload["kv_transfer_params"] = kv_transfer_params

        return await self._forward_to_decode(endpoint_path, phase2_payload, stream=is_stream)

    async def _forward_to_decode(
        self,
        endpoint_path: str,
        payload: dict[str, Any],
        *,
        stream: bool,
    ) -> Any:
        url = f"{self.local_decode_url}{endpoint_path}"
        if not stream:
            resp = await self.client.post(url, json=payload)
            return JSONResponse(content=resp.json(), status_code=resp.status_code)

        upstream = await self.client.send(self.client.build_request("POST", url, json=payload), stream=True)
        if upstream.status_code != 200:
            body = await upstream.aread()
            await upstream.aclose()
            return Response(content=body, status_code=upstream.status_code, media_type="application/json")

        async def _stream_proxy() -> Any:
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await upstream.aclose()

        return StreamingResponse(_stream_proxy(), media_type="text/event-stream")


def create_sidecar_app(sidecar: RoutingSidecar) -> FastAPI:
    app = FastAPI(title=f"llmd-lite Decode Routing Sidecar ({sidecar.decode_pod_id})")
    app.state.sidecar = sidecar

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "decode_pod_id": sidecar.decode_pod_id,
            "disagg_requests": sidecar.disagg_requests,
            "bypass_requests": sidecar.bypass_requests,
        }

    @app.post("/v1/completions")
    async def completions(request: Request) -> Any:
        body = await request.json()
        headers = {k.lower(): v for k, v in request.headers.items()}
        return await sidecar.handle_inference("/v1/completions", body, headers)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        body = await request.json()
        headers = {k.lower(): v for k, v in request.headers.items()}
        return await sidecar.handle_inference("/v1/chat/completions", body, headers)

    return app
