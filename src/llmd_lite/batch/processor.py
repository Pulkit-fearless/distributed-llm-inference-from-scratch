"""Milestone 6: OpenAI-compatible `/v1/batches` + Gated Async Processor.

First principles:
Offline batch workloads (evals, document indexing, synthetic data) can run at 50% lower cost
if they soak up spare GPU capacity left idle between interactive traffic bursts — PROVIDED
they never push interactive P90 TTFT/TPOT over SLO.
The Gated Async Processor:
1. Exposes an OpenAI-compatible `/v1/batches` API (`submit_batch`, `get_batch`, `cancel_batch`).
2. Tags every dispatched item with `x-llm-d-inference-objective: batch` (lowest PriorityBand).
3. Continuously polls a saturation/headroom gate (`saturation_fn`) and pauses dispatch when
   interactive traffic saturates the pool, resuming automatically when headroom opens!
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from llmd_lite.protocol.types import (
    HEADER_FAIRNESS_ID,
    HEADER_OBJECTIVE,
    BatchCreateRequest,
    BatchJob,
    BatchStatus,
)


@dataclass
class BatchProcessorConfig:
    max_concurrent_batch_items: int = 4
    saturation_pause_threshold: float = 0.70  # Pause batch dispatch when cluster saturation >= 70%
    poll_interval_s: float = 0.02
    internal_caller_token: str = "llmd-internal-batch"


class GatedBatchProcessor:
    """Dispatches `/v1/batches` items into the Proxy only when interactive SLO headroom exists."""

    def __init__(
        self,
        *,
        proxy_url: str,
        saturation_fn: Callable[[], float] | None = None,
        config: BatchProcessorConfig | None = None,
    ) -> None:
        self.proxy_url = proxy_url.rstrip("/")
        self.saturation_fn = saturation_fn or (lambda: 0.0)
        self.config = config or BatchProcessorConfig()
        self._jobs: dict[str, BatchJob] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self.gate_pauses = 0

    async def submit_batch(self, req: BatchCreateRequest) -> BatchJob:
        job = BatchJob(
            status=BatchStatus.IN_PROGRESS,
            total_requests=len(req.items),
            fairness_id=req.fairness_id,
            metadata=dict(req.metadata),
        )
        self._jobs[job.id] = job
        self._tasks[job.id] = asyncio.create_task(self._run_job(job, req))
        return job

    def get_batch(self, batch_id: str) -> BatchJob | None:
        return self._jobs.get(batch_id)

    def cancel_batch(self, batch_id: str) -> BatchJob | None:
        job = self._jobs.get(batch_id)
        if job is None:
            return None
        job.status = BatchStatus.CANCELLED
        task = self._tasks.get(batch_id)
        if task is not None and not task.done():
            task.cancel()
        return job

    async def wait_for_batch(self, batch_id: str, timeout_s: float = 30.0) -> BatchJob:
        task = self._tasks.get(batch_id)
        if task is not None:
            await asyncio.wait_for(task, timeout=timeout_s)
        job = self._jobs[batch_id]
        return job

    async def _run_job(self, job: BatchJob, req: BatchCreateRequest) -> None:
        sem = asyncio.Semaphore(self.config.max_concurrent_batch_items)

        async def _dispatch_one(item_idx: int) -> None:
            item = req.items[item_idx]
            async with sem:
                # Gate: wait while interactive traffic is saturating the cluster
                while self.saturation_fn() >= self.config.saturation_pause_threshold:
                    if job.status == BatchStatus.CANCELLED:
                        return
                    self.gate_pauses += 1
                    await asyncio.sleep(self.config.poll_interval_s)

                if job.status == BatchStatus.CANCELLED:
                    return

                headers = {
                    "x-llmd-internal-token": self.config.internal_caller_token,
                    HEADER_OBJECTIVE: "batch",
                    HEADER_FAIRNESS_ID: job.fairness_id,
                }
                payload = {
                    "model": item.model,
                    "prompt": item.prompt,
                    "max_tokens": item.max_tokens,
                    "stream": False,
                }
                try:
                    async with httpx.AsyncClient(timeout=30.0) as client:
                        resp = await client.post(
                            f"{self.proxy_url}/v1/completions",
                            json=payload,
                            headers=headers,
                        )
                        if resp.status_code == 200:
                            job.completed_requests += 1
                            job.results.append(
                                {
                                    "custom_id": item.custom_id,
                                    "status_code": 200,
                                    "response": resp.json(),
                                }
                            )
                        else:
                            job.failed_requests += 1
                            job.results.append(
                                {
                                    "custom_id": item.custom_id,
                                    "status_code": resp.status_code,
                                    "error": resp.text,
                                }
                            )
                except Exception as exc:
                    job.failed_requests += 1
                    job.results.append(
                        {"custom_id": item.custom_id, "status_code": 500, "error": str(exc)}
                    )

        try:
            await asyncio.gather(*(_dispatch_one(i) for i in range(len(req.items))))
            if job.status != BatchStatus.CANCELLED:
                job.status = (
                    BatchStatus.COMPLETED
                    if job.failed_requests < job.total_requests or job.total_requests == 0
                    else BatchStatus.FAILED
                )
                job.completed_at = time.time()
        except asyncio.CancelledError:
            job.status = BatchStatus.CANCELLED
            job.completed_at = time.time()

    async def shutdown(self) -> None:
        for task in self._tasks.values():
            if not task.done():
                task.cancel()
        for task in self._tasks.values():
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
