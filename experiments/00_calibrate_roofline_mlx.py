"""Experiment 00 — Calibrate (and test) the roofline step model against live MLX on this Mac.

The simulator's step time is `max(FLOPs / (peak * MFU), bytes / (BW * MBU)) + overhead`.
Peaks come from spec sheets; MFU, MBU and overhead are efficiency *assumptions*. This script
measures real forward passes of Qwen2.5-1.5B-Instruct-4bit with mlx-lm at batch size 1 and
fits those three numbers for the M4 Pro profile:

  * decode (1 new token at context C) is memory-bound, so  t = overhead + bytes(C) / (BW * MBU)
    is linear in bytes read -> least squares gives overhead and MBU;
  * long prefills (N tokens) are compute-bound, so  t = overhead + FLOPs(N) / (peak * MFU)
    -> least squares on N >= 512 gives MFU;
then reports the error of the full roofline model on every measured point.

Scope (be honest when quoting it): one device, one model, batch size 1, no concurrent
requests. It validates the *shape* of the step model (compute- vs memory-bound regimes) on
real hardware; it does not calibrate the H100/L40S profiles used in experiments 01-07.
Requires `uv sync --extra mlx` on Apple Silicon. Run it on an otherwise idle machine.
"""

from __future__ import annotations

import time

import numpy as np
from _common import save, write_markdown

from llmd_lite.protocol.types import GpuProfileName
from llmd_lite.workers.gpu_profiles import (
    QWEN_1_5B_4BIT,
    get_gpu_profile,
    step_time_ms,
    with_calibration,
)

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
PREFILL_N = [32, 64, 128, 256, 512, 1024, 2048]
DECODE_CTX = [128, 512, 1024, 2048, 4096]
REPEATS = 5


def measure() -> tuple[dict[int, float], dict[int, float]]:
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.models.cache import make_prompt_cache

    model, _ = mlx_lm.load(MODEL)
    rng = np.random.default_rng(0)

    def ids(n: int) -> mx.array:
        return mx.array(rng.integers(1000, 30000, size=n).tolist())[None]

    def prefill(n: int) -> float:
        cache = make_prompt_cache(model)
        x = ids(n)
        mx.eval(x)
        t0 = time.perf_counter()
        mx.eval(model(x, cache=cache))
        return (time.perf_counter() - t0) * 1000.0

    def decode(ctx: int, steps: int = 32) -> float:
        cache = make_prompt_cache(model)
        x = ids(ctx)
        for i in range(0, ctx, 2048):  # build the context like mlx_lm (2048-token chunks)
            mx.eval(model(x[:, i : i + 2048], cache=cache))
        tok = mx.array([[1234]])
        mx.eval(model(tok, cache=cache))  # warm the decode shape
        t0 = time.perf_counter()
        for _ in range(steps):
            logits = model(tok, cache=cache)
            tok = mx.argmax(logits[:, -1:], axis=-1)
            mx.eval(tok)
        return (time.perf_counter() - t0) * 1000.0 / steps

    prefill(64)  # warm-up / kernel compilation
    pre = {n: float(np.median([prefill(n) for _ in range(REPEATS)])) for n in PREFILL_N}
    dec = {c: float(np.median([decode(c) for _ in range(REPEATS)])) for c in DECODE_CTX}
    return pre, dec


def fit(pre: dict[int, float], dec: dict[int, float]) -> tuple[float, float, float]:
    hw, m = get_gpu_profile(GpuProfileName.M4_PRO), QWEN_1_5B_4BIT
    # Decode: t = overhead + bytes / (BW * MBU)
    byts = np.array([m.weight_bytes + (c + 1) * m.kv_bytes_per_token + m.kv_bytes_per_token for c in DECODE_CTX])
    t = np.array([dec[c] for c in DECODE_CTX])
    slope, overhead = np.polyfit(byts, t, 1)
    mbu = 1.0 / (slope / 1000.0 * hw.hbm_bandwidth_gbs * 1e9)
    # Prefill (compute-bound points): t - overhead = FLOPs / (peak * MFU)
    big = [n for n in PREFILL_N if n >= 512]
    flops = np.array([2 * m.params * n + 4 * m.n_layers * m.d_model * n * (n + 1) / 2 for n in big])
    tp = np.array([pre[n] - overhead for n in big]) / 1000.0
    inv = float(np.dot(flops, tp) / np.dot(flops, flops))  # seconds per FLOP
    mfu = 1.0 / (inv * hw.peak_tflops * 1e12)
    return float(mfu), float(mbu), float(max(0.0, overhead))


def main() -> None:
    pre, dec = measure()
    mfu, mbu, overhead = fit(pre, dec)
    hw = with_calibration(get_gpu_profile(GpuProfileName.M4_PRO), mfu=mfu, mbu=mbu, overhead_ms=overhead)
    m = QWEN_1_5B_4BIT
    rows = []
    for n in PREFILL_N:
        model_ms = step_time_ms(hw, m, [(n, 0)])
        rows.append(("prefill", n, pre[n], model_ms))
    for c in DECODE_CTX:
        model_ms = step_time_ms(hw, m, [(1, c)])
        rows.append(("decode", c, dec[c], model_ms))
    errs = {k: [abs(mm - meas) / meas for kind, _, meas, mm in rows if kind == k] for k in ("prefill", "decode")}
    md = "## Experiment 00 — roofline calibration on Apple M4 Pro (Qwen2.5-1.5B-Instruct-4bit, mlx-lm, batch 1)\n\n"
    md += f"Fitted: MFU = {mfu:.3f}, MBU = {mbu:.3f}, overhead = {overhead:.2f} ms "
    md += f"(peak {hw.peak_tflops} TFLOPS / {hw.hbm_bandwidth_gbs} GB/s assumed).\n\n"
    md += "| phase | tokens / context | measured (ms) | roofline model (ms) | error |\n|---|---|---|---|---|\n"
    for kind, n, meas, mm in rows:
        md += f"| {kind} | {n} | {meas:.2f} | {mm:.2f} | {100 * (mm - meas) / meas:+.1f}% |\n"
    md += (
        f"\nMean absolute percentage error: prefill {100 * np.mean(errs['prefill']):.1f}%, "
        f"decode {100 * np.mean(errs['decode']):.1f}% (median of {REPEATS} repeats per point).\n"
    )
    write_markdown("00_calibration", md)
    save("00_calibration", {"mfu": mfu, "mbu": mbu, "overhead_ms": overhead, "points": rows})


if __name__ == "__main__":
    main()
