"""Synthetic workloads for the discrete-event experiments.

* `ChatWorkload`: multi-turn sessions that share a small set of long system prompts (agents /
  RAG templates), Poisson session arrivals, closed-loop turns with think time, each turn's
  prompt = previous turns (including the model's previous answers) + a new user message, so
  prefix caching matters both across sessions (shared system prompt) and within a session.
* `poisson_requests`: open-loop Poisson arrivals of independent requests from a factory.

Text is made of short words; with the fallback tokenizer one word ~ 2 tokens (word + space).
"""

from __future__ import annotations

import asyncio
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from llmd_lite import clock
from llmd_lite.protocol.types import ChatMessage
from llmd_lite.sim.des import SimCluster

WORDS = ["the", "a", "of", "to", "and", "in", "is", "it", "for", "on", "with", "as", "at", "by", "from", "that", "this", "be", "are", "was", "not", "or", "but", "if", "we", "can", "will", "all", "one", "two", "new", "use", "data", "model", "cache", "token", "batch", "query", "user", "agent", "tool", "call", "plan", "step", "code", "file", "test", "run", "time", "list", "map", "key", "value", "node", "pod", "gpu", "load", "fast", "slow", "left", "right", "next", "last", "first", "more", "less", "high", "low", "hot", "cold", "warm", "read", "write", "send", "get", "set", "put", "out", "add", "sum", "max", "min", "avg", "log", "err", "ok", "yes", "no", "why", "how", "what", "when", "where", "which", "who"]


def text_of(rng: random.Random, n_words: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(max(1, n_words)))


def lognormal_int(rng: random.Random, mean: float, sigma: float, lo: int, hi: int) -> int:
    mu = math.log(max(1.0, mean)) - sigma * sigma / 2
    return int(min(hi, max(lo, rng.lognormvariate(mu, sigma))))


@dataclass
class Tenant:
    name: str
    weight: float = 1.0
    objective: str = "standard"


@dataclass
class ChatWorkload:
    qps: float
    duration_s: float
    n_system_prompts: int = 8
    system_words: int = 600
    zipf_s: float = 1.1
    min_turns: int = 2
    max_turns: int = 6
    user_words_mean: float = 60.0
    out_tokens_mean: float = 120.0
    out_tokens_max: int = 512
    think_time_s: float = 3.0
    tenants: list[Tenant] = field(default_factory=lambda: [Tenant("default")])
    slo_ttft_ms: float | None = None
    slo_tpot_ms: float | None = None

    @property
    def mean_turns(self) -> float:
        return (self.min_turns + self.max_turns) / 2


async def drive_chat(cluster: SimCluster, wl: ChatWorkload, rng: random.Random) -> None:
    systems = [text_of(rng, wl.system_words) for _ in range(wl.n_system_prompts)]
    popularity = [1.0 / (i + 1) ** wl.zipf_s for i in range(wl.n_system_prompts)]
    session_rate = wl.qps / wl.mean_turns
    tenant_weights = [t.weight for t in wl.tenants]
    start = clock.now()

    async def session(sid: int) -> None:
        tenant = rng.choices(wl.tenants, weights=tenant_weights)[0]
        msgs = [ChatMessage(role="system", content=rng.choices(systems, weights=popularity)[0])]
        for _ in range(rng.randint(wl.min_turns, wl.max_turns)):
            msgs.append(ChatMessage(role="user", content=text_of(rng, lognormal_int(rng, wl.user_words_mean, 0.6, 4, 600))))
            res = await cluster.request(
                messages=list(msgs),
                max_tokens=lognormal_int(rng, wl.out_tokens_mean, 0.7, 4, wl.out_tokens_max),
                tenant=tenant.name,
                objective=tenant.objective,
                session_id=f"{tenant.name}:s{sid}",
                slo_ttft_ms=wl.slo_ttft_ms,
                slo_tpot_ms=wl.slo_tpot_ms,
            )
            if res.shed or res.status != 200 or clock.now() - start > wl.duration_s:
                return
            msgs.append(ChatMessage(role="assistant", content=res.text))
            await asyncio.sleep(rng.expovariate(1.0 / wl.think_time_s))

    sid = 0
    while clock.now() - start < wl.duration_s:
        await asyncio.sleep(rng.expovariate(session_rate))
        cluster.spawn(session(sid))
        sid += 1


async def poisson_requests(
    cluster: SimCluster,
    *,
    rate: float | Callable[[float], float],
    duration_s: float,
    rng: random.Random,
    make: Callable[[random.Random, int], dict[str, Any]],
) -> None:
    """Open-loop arrivals; `rate` may be a function of elapsed time (thinning for ramps)."""
    start = clock.now()
    i = 0
    peak = rate if not callable(rate) else max(rate(t) for t in range(int(duration_s) + 1))
    while True:
        await asyncio.sleep(rng.expovariate(peak))
        elapsed = clock.now() - start
        if elapsed >= duration_s:
            return
        if callable(rate) and rng.random() > rate(elapsed) / peak:
            continue
        cluster.spawn(cluster.request(**make(rng, i)))
        i += 1
