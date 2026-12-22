"""Shared helpers for the discrete-event experiments: parallel grids, aggregation, reporting.

Every experiment cell (policy x load x seed) is an independent, deterministic DES run on a
virtual clock, so cells run in parallel processes and results are exactly reproducible.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

RESULTS = Path(__file__).parent / "results"
SEEDS = [1, 2, 3]


def run_grid(fn: Callable[..., dict[str, float]], cells: Iterable[dict[str, Any]], workers: int | None = None) -> list[dict[str, Any]]:
    cells = list(cells)
    os.environ.setdefault("PYTHONHASHSEED", "0")
    n = workers or min(len(cells), max(1, (os.cpu_count() or 2) - 2))
    if n <= 1:
        outs = [fn(**c) for c in cells]
    else:
        with ProcessPoolExecutor(max_workers=n) as pool:
            outs = list(pool.map(_call, [(fn, c) for c in cells]))
    return [{**c, **o} for c, o in zip(cells, outs, strict=True)]


def _call(args: tuple[Callable[..., dict[str, float]], dict[str, Any]]) -> dict[str, float]:
    fn, kw = args
    return fn(**kw)


def aggregate(rows: list[dict[str, Any]], by: list[str], metrics: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in by), []).append(r)
    out = []
    for key, rs in groups.items():
        agg: dict[str, Any] = dict(zip(by, key, strict=True))
        agg["n_seeds"] = len(rs)
        for m in metrics:
            vals = np.array([r[m] for r in rs if m in r], dtype=float)
            agg[m] = float(vals.mean()) if vals.size else float("nan")
            agg[m + "_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        out.append(agg)
    return out


def fmt(v: float, std: float, digits: int = 1) -> str:
    return f"{v:.{digits}f} ± {std:.{digits}f}"


def table(aggs: list[dict[str, Any]], cols: list[tuple[str, str, int]], keys: list[str]) -> str:
    """cols = [(metric, header, digits)], keys = grouping columns shown first."""
    head = "| " + " | ".join(keys + [h for _, h, _ in cols]) + " |"
    sep = "|" + "---|" * (len(keys) + len(cols))
    lines = [head, sep]
    for a in aggs:
        cells = [str(a[k]) for k in keys] + [fmt(a[m], a[m + "_std"], d) for m, _, d in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save(name: str, payload: dict[str, Any]) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def write_markdown(name: str, text: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.md"
    path.write_text(text)
    print(text)
    sys.stdout.flush()
    return path
