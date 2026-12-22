"""Milestone 5: Decode Pod Routing Sidecar.

First principles:
Why put the 2-phase P -> D coordinator in a **sidecar co-located with the Decode pod**
instead of inside the centralized L7 Proxy?
1. The L7 Proxy stays stateless and ultra-thin: it routes to one backend URL (`decode_sidecar_url`)
   and attaches one header (`x-prefiller-host-port`).
2. When EPP's `DisaggDecider` skips prefill (`x-prefiller-host-port` absent), the sidecar
   forwards directly to `localhost` Decode with near-zero latency.
3. When remote prefill IS needed, the sidecar executes:
   - Phase 1: `POST {prefill_url}/v1/...` with `max_tokens=1, stream=False, do_remote_decode=True`
   - Phase 2: `POST {local_decode_url}/v1/...` with `do_remote_prefill=True` and the returned
     `kv_transfer_params`, streaming SSE tokens back to the Proxy!
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from llmd_lite.protocol.types import HEADER_PREFILL_POD, HEADER_PREFILLER_HOST_PORT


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

    async def handle_inference(
        self,
        endpoint_path: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> Any:
        prefill_url = headers.get(HEADER_PREFILLER_HOST_PORT)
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

        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            p1_resp = await client.post(
                f"{prefill_url.rstrip('/')}{endpoint_path}",
                json=phase1_payload,
            )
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
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(url, json=payload)
                return JSONResponse(content=resp.json(), status_code=resp.status_code)

        async def _stream_proxy() -> AsyncIterator[bytes]:
            async with (
                httpx.AsyncClient(timeout=self.timeout_s) as client,
                client.stream("POST", url, json=payload) as resp,
            ):
                async for chunk in resp.aiter_bytes():
                    yield chunk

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
