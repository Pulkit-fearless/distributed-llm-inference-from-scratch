"""Single time source for every component.

Why: TTLs, deadlines, staleness and latency measurements must all be in the same clock.
Inside an event loop we use `loop.time()` (monotonic in production, virtual in the
discrete-event simulator); outside a loop we fall back to `time.monotonic()`, which is what
the default asyncio loop uses, so both paths agree.
"""

from __future__ import annotations

import asyncio
import time


def now() -> float:
    """Seconds on the current loop's clock (monotonic, or virtual under the DES loop)."""
    try:
        return asyncio.get_running_loop().time()
    except RuntimeError:
        return time.monotonic()
