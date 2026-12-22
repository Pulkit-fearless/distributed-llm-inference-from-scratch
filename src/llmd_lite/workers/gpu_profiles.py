"""Hardware/model specs and a roofline step-time model for one continuous-batching iteration.

First principles
----------------
A transformer serving engine runs *iterations*. In each iteration one forward pass processes
every scheduled token of every running sequence: prompt-chunk tokens (prefill) and one token
per decoding sequence. The time of that forward pass is bounded by the slower of two
resources (a roofline):

    compute_s = FLOPs / (peak_flops * MFU)
        FLOPs = 2 * params * new_tokens                      (all linear layers)
              + 4 * n_layers * d_model * sum(attended ctx)   (QK^T and AV)
    memory_s  = bytes / (peak_bw * MBU)
        bytes = weight_bytes                                  (read once per iteration)
              + kv_bytes_per_token * (KV read by attention + KV written)

    step_ms   = 1000 * max(compute_s, memory_s) / tp + overhead_ms (+ TP all-reduce latency)

Consequences that the old per-request formulas had to hard-code now *emerge*:
  * a decode-only batch is memory-bound (weights + KV reads), so TPOT is ~flat in batch size
    until compute catches up;
  * a step that also carries a 2,048-token prompt chunk becomes compute-bound and takes
    several times longer, and every decoding sequence in that step waits for it — this is
    prefill/decode interference, and the reason P/D disaggregation helps TPOT;
  * k concurrent prompts share the same FLOPs budget, so they cannot finish faster than
    k times one prompt (compute is conserved).

What is assumed (not measured) and must be stated whenever results are quoted:
  * `peak_tflops`, `hbm_bandwidth_gbs`: vendor spec sheets (dense FP16/BF16, no sparsity);
  * `mfu`, `mbu`, `overhead_ms`: achievable-efficiency assumptions. For the M4 Pro profile
    experiments/00_calibrate_roofline_mlx.py fits them to live MLX measurements (batch=1
    only); the datacenter GPU values are assumptions, not calibrations.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from llmd_lite.protocol.types import GpuProfileName


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params: float  # parameters touched per token (active params for MoE)
    n_layers: int
    d_model: int
    n_kv_heads: int
    head_dim: int
    bytes_per_param: float = 2.0
    kv_bytes_per_elem: float = 2.0

    @property
    def weight_bytes(self) -> float:
        return self.params * self.bytes_per_param

    @property
    def kv_bytes_per_token(self) -> float:
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.kv_bytes_per_elem


# Llama-3.1-8B (config.json: 32 layers, hidden 4096, 8 KV heads, head_dim 128) in BF16.
LLAMA_3_8B = ModelSpec("Llama-3.1-8B", 8.03e9, 32, 4096, 8, 128)
# Qwen2.5-1.5B-Instruct (28 layers, hidden 1536, 2 KV heads, head_dim 128); MLX 4-bit weights
# with group-64 scales ~= 4.5 bits/param.
QWEN_1_5B_4BIT = ModelSpec("Qwen2.5-1.5B-Instruct-4bit", 1.54e9, 28, 1536, 2, 128, bytes_per_param=4.5 / 8)


@dataclass(frozen=True)
class GpuProfile:
    name: GpuProfileName
    display_name: str
    hbm_gb: float
    peak_tflops: float  # dense FP16/BF16 tensor peak (spec sheet)
    hbm_bandwidth_gbs: float  # peak memory bandwidth (spec sheet)
    mfu: float = 0.5  # ASSUMED achievable fraction of peak compute
    mbu: float = 0.8  # ASSUMED achievable fraction of peak bandwidth
    overhead_ms: float = 1.0  # ASSUMED per-iteration scheduling / launch overhead
    allreduce_latency_ms: float = 0.01  # per all-reduce when tp > 1
    pcie_gbs: float = 25.0  # host<->device copies (CPU-tier reloads)
    rdma_gbs: float = 45.0  # ~400 Gb/s NIC
    tcp_gbs: float = 2.5  # ~25 Gb/s TCP
    default_model: ModelSpec = LLAMA_3_8B


GPU_PROFILES: dict[GpuProfileName, GpuProfile] = {
    GpuProfileName.H100_SXM: GpuProfile(
        GpuProfileName.H100_SXM, "NVIDIA H100 SXM (80GB)", 80.0, 989.0, 3350.0
    ),
    GpuProfileName.A100_80G: GpuProfile(
        GpuProfileName.A100_80G, "NVIDIA A100 SXM (80GB)", 80.0, 312.0, 2039.0, rdma_gbs=25.0, tcp_gbs=2.0
    ),
    GpuProfileName.L40S: GpuProfile(
        GpuProfileName.L40S,
        "NVIDIA L40S (48GB)",
        48.0,
        362.0,
        864.0,
        allreduce_latency_ms=0.05,
        pcie_gbs=25.0,
        rdma_gbs=12.0,
        tcp_gbs=1.25,
    ),
    # Apple M4 Pro (20-core GPU, 48GB unified). Peak numbers are approximate; mfu/mbu/overhead
    # are assumptions until fitted with experiments/00.
    GpuProfileName.M4_PRO: GpuProfile(
        GpuProfileName.M4_PRO,
        "Apple M4 Pro (48GB unified)",
        48.0,
        9.2,
        273.0,
        mfu=0.5,
        mbu=0.7,
        overhead_ms=5.0,
        allreduce_latency_ms=0.0,
        pcie_gbs=100.0,
        rdma_gbs=10.0,
        tcp_gbs=2.5,
        default_model=QWEN_1_5B_4BIT,
    ),
}


def get_gpu_profile(name: GpuProfileName | str) -> GpuProfile:
    if isinstance(name, str):
        name = GpuProfileName(name)
    return GPU_PROFILES[name]


def with_calibration(profile: GpuProfile, *, mfu: float, mbu: float, overhead_ms: float) -> GpuProfile:
    return replace(profile, mfu=mfu, mbu=mbu, overhead_ms=overhead_ms)


def step_time_ms(
    hw: GpuProfile,
    model: ModelSpec,
    work: Sequence[tuple[int, int]],
    *,
    tp_size: int = 1,
    extra_bytes: float = 0.0,
) -> float:
    """Roofline time of one iteration.

    `work` = [(new_tokens, ctx_before)] per scheduled sequence: a decoding sequence is
    `(1, ctx)`, a prompt chunk is `(chunk_len, already_computed_len)`.
    `extra_bytes` = host->device KV reloads performed in this iteration (over PCIe).
    """
    new_tokens = sum(n for n, _ in work)
    if new_tokens <= 0:
        return 0.0
    tp = max(1, tp_size)
    # Each new token at position p attends to p+1 positions.
    attended = sum(n * c + n * (n + 1) / 2 for n, c in work)
    flops = 2.0 * model.params * new_tokens + 4.0 * model.n_layers * model.d_model * attended
    kv_read = sum(c + n for n, c in work) * model.kv_bytes_per_token
    kv_write = new_tokens * model.kv_bytes_per_token
    compute_s = flops / (hw.peak_tflops * 1e12 * hw.mfu * tp)
    memory_s = (model.weight_bytes + kv_read + kv_write) / (hw.hbm_bandwidth_gbs * 1e9 * hw.mbu * tp)
    reload_s = extra_bytes / (hw.pcie_gbs * 1e9) if extra_bytes > 0 else 0.0
    comm_ms = 2.0 * model.n_layers * hw.allreduce_latency_ms if tp > 1 else 0.0
    return 1000.0 * (max(compute_s, memory_s) + reload_s) + hw.overhead_ms + comm_ms


def prefill_ms(
    hw: GpuProfile,
    model: ModelSpec,
    *,
    uncached_tokens: int,
    cached_tokens: int = 0,
    tp_size: int = 1,
    chunk_tokens: int = 2048,
) -> float:
    """Isolated prefill time (one request, nothing else running), in budget-sized chunks."""
    total, done = 0.0, cached_tokens
    remaining = max(1, uncached_tokens)
    while remaining > 0:
        n = min(chunk_tokens, remaining)
        total += step_time_ms(hw, model, [(n, done)], tp_size=tp_size)
        done += n
        remaining -= n
    return total


def decode_step_ms(
    hw: GpuProfile, model: ModelSpec, *, batch_size: int, avg_ctx: int, tp_size: int = 1
) -> float:
    """Iteration time of a decode-only batch (= TPOT seen by each sequence in it)."""
    return step_time_ms(hw, model, [(1, avg_ctx)] * max(1, batch_size), tp_size=tp_size)


def kv_transfer_ms(
    hw: GpuProfile, model: ModelSpec, *, num_tokens: int, transport: str = "rdma"
) -> tuple[float, float]:
    """P->D (or peer) KV transfer: `base_rtt + bytes / link_bandwidth`. Returns (ms, bytes)."""
    kv_bytes = max(1, num_tokens) * model.kv_bytes_per_token
    if transport == "rdma":
        bw, rtt = hw.rdma_gbs, 0.05
    elif transport == "mlx_local":
        bw, rtt = hw.pcie_gbs, 0.05
    else:  # tcp
        bw, rtt = hw.tcp_gbs, 0.5
    return rtt + kv_bytes / (bw * 1e9) * 1000.0, kv_bytes
