"""A virtual-time asyncio event loop for discrete-event simulation.

Why: the quantitative experiments need (a) one consistent clock for GPU work, queueing,
metric staleness, TTLs and timeouts, (b) determinism, and (c) speed. Real HTTP + scaled
sleeps give none of these (1 ms of real Python overhead is 20 ms of "simulated" time at
time_scale=0.05). Instead we run the *unchanged* production asyncio code (EPP, flow control,
scorers, data layer, KV index, simulated engines) on an event loop whose clock jumps straight
to the next scheduled timer whenever nothing is runnable. Every component reads time through
`loop.time()` (see llmd_lite/clock.py), so a 30 s flow-control TTL is 30 simulated seconds.

Constraints: no real I/O and no threads inside the simulation (a thread finishing would be
observed at an arbitrary virtual time). Run the predictor with `background_training=False`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


class VirtualTimeLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        super().__init__()
        self._virtual_now = 0.0
        real_select = self._selector.select  # type: ignore[attr-defined]
        polls = 0

        def select(timeout: float | None = None) -> Any:
            # A DES has no real I/O; only poll the OS selector (one syscall) occasionally, or
            # when nothing else is scheduled, instead of on every loop iteration.
            nonlocal polls
            polls += 1
            if timeout is None or polls % 256 == 0:
                events = real_select(0)
                if events:
                    return events
            if timeout is None:
                raise RuntimeError("DES deadlock: nothing runnable and no timers scheduled")
            if timeout > 0:
                self._virtual_now += timeout
            return []

        self._selector.select = select  # type: ignore[attr-defined]

    def time(self) -> float:
        return self._virtual_now


def run_virtual(main: Coroutine[Any, Any, T]) -> T:
    loop = VirtualTimeLoop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(main)
    finally:
        asyncio.set_event_loop(None)
        loop.close()
