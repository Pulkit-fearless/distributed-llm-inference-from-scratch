"""Calibrated GPU hardware profiles and physics latency models.

First principles:
LLM inference splits into two radically different hardware regimes:
1. Prefill (compute-bound): processes all N uncached prompt tokens in parallel.
   - Linear projections / FFN scale as O(N).
   - Self-attention scales as O(N * (N + C)) where C is cached prefix length, so at long
     contexts the quadratic term dominates compute.
   - Tensor parallelism (TP) divides compute by tp_size but adds 2 AllReduce collectives
     per transformer layer.
2. Decode (memory-bandwidth-bound): generates 1 token per step per active request, reading
   all model weights + active KV cache from HBM on every step.
   - Time per output token (TPOT) is dominated by (weight_bytes + kv_bytes_read) / HBM_BW.
   - As batch size (running_reqs) grows, decode stays roughly flat until compute saturation,
     while KV bytes read grows linearly with total active context.
3. KV Transfer (P -> D disaggregation): moving KV tensors from Prefill to Decode scales as
   `kv_bytes / link_bandwidth + base_rtt`.
   - Over 400 Gbps RDMA (~50 GB/s), transferring 2K tokens takes ~1-3 ms (win!).
   - Over 10-25 Gbps TCP (~1.25-3.1 GB/s), transfer can exceed prefill savings on short prompts!
"""

from __future__ import annotations

from dataclasses import dataclass

from llmd_lite.protocol.types import GpuProfileName


@dataclass(frozen=True)
class GpuProfile:
    name: GpuProfileName
    display_name: str
    hbm_gb: float
    hbm_bandwidth_gbps: float  # GB/s effective HBM bandwidth
    fp16_tflops: float  # Effective FP16 tensor TFLOPS
    allreduce_latency_ms: float  # Per-layer TP AllReduce overhead (NVLink vs PCIe)
    rdma_bandwidth_gbps: float  # GB/s for RDMA/InfiniBand KV transfer
    tcp_bandwidth_gbps: float  # GB/s for TCP/Ethernet KV transfer
    # Calibrated model assumptions (default: 7B-8B FP16 or 70B TP8 proxy)
    model_weights_gb: float = 14.0
    kv_bytes_per_token: int = 131_072  # 128 KB/token (e.g. Llama-3-8B GQA FP16)
    num_layers: int = 32
    flops_per_token_linear: float = 1.6e10  # ~2 * params (8B) FLOPs per token
    flops_per_token_attn_coeff: float = 2.0e6  # quadratic attention FLOPs coefficient


GPU_PROFILES: dict[GpuProfileName, GpuProfile] = {
    GpuProfileName.H100_SXM: GpuProfile(
        name=GpuProfileName.H100_SXM,
        display_name="NVIDIA H100 SXM (80GB)",
        hbm_gb=80.0,
        hbm_bandwidth_gbps=2600.0,  # ~78% of 3.35 TB/s peak
        fp16_tflops=520.0,  # effective sustained MFU
        allreduce_latency_ms=0.015,
        rdma_bandwidth_gbps=45.0,  # ~400 Gbps InfiniBand/RoCE
        tcp_bandwidth_gbps=2.5,  # ~25 Gbps TCP
    ),
    GpuProfileName.L40S: GpuProfile(
        name=GpuProfileName.L40S,
        display_name="NVIDIA L40S (48GB)",
        hbm_gb=48.0,
        hbm_bandwidth_gbps=680.0,  # ~79% of 864 GB/s GDDR6
        fp16_tflops=160.0,  # ~3.2x slower than H100 SXM
        allreduce_latency_ms=0.065,  # PCIe Gen4 AllReduce penalty
        rdma_bandwidth_gbps=12.0,
        tcp_bandwidth_gbps=1.25,  # 10 Gbps TCP
    ),
    GpuProfileName.A100_80G: GpuProfile(
        name=GpuProfileName.A100_80G,
        display_name="NVIDIA A100 SXM (80GB)",
        hbm_gb=80.0,
        hbm_bandwidth_gbps=1550.0,
        fp16_tflops=220.0,
        allreduce_latency_ms=0.025,
        rdma_bandwidth_gbps=25.0,
        tcp_bandwidth_gbps=2.0,
    ),
    GpuProfileName.M4_PRO: GpuProfile(
        name=GpuProfileName.M4_PRO,
        display_name="Apple M4 Pro (48GB Unified)",
        hbm_gb=48.0,
        hbm_bandwidth_gbps=273.0,
        fp16_tflops=32.0,
        allreduce_latency_ms=0.0,
        rdma_bandwidth_gbps=20.0,
        tcp_bandwidth_gbps=2.5,
        model_weights_gb=1.0,  # Qwen2.5-1.5B-4bit
        kv_bytes_per_token=32_768,
        num_layers=28,
        flops_per_token_linear=3.0e9,
    ),
}


def get_gpu_profile(name: GpuProfileName | str) -> GpuProfile:
    if isinstance(name, str):
        name = GpuProfileName(name)
    return GPU_PROFILES[name]


def compute_prefill_ms(
    profile: GpuProfile,
    *,
    uncached_tokens: int,
    cached_tokens: int = 0,
    tp_size: int = 1,
    concurrent_prefills: int = 1,
    active_decode_reqs: int = 0,
    p2p_pulled_tokens: int = 0,
    cpu_reloaded_tokens: int = 0,
) -> float:
    """Physics-based prefill TTFT (ms) including O(N^2) attention, TP AllReduce, and tier reload."""
    tp = max(1, tp_size)
    n = max(1, uncached_tokens)
    total_ctx = n + max(0, cached_tokens)

    # Linear FFN/projections: O(N) + Quadratic attention: O(N * total_ctx)
    linear_flops = n * profile.flops_per_token_linear
    attn_flops = n * total_ctx * profile.flops_per_token_attn_coeff
    effective_flops_per_ms = (profile.fp16_tflops * 1e12 / 1000.0) * (tp**0.92)
    compute_ms = (linear_flops + attn_flops) / effective_flops_per_ms

    # TP AllReduce overhead across layers (2 AllReduces per layer when tp > 1)
    tp_comm_ms = (2.0 * profile.num_layers * profile.allreduce_latency_ms) if tp > 1 else 0.0

    # Contention from concurrent prefills and co-located decode iterations (chunked prefill interference)
    contention = 1.0 + 0.35 * max(0, concurrent_prefills - 1) + 0.12 * max(0, active_decode_reqs)

    # Reloading cached blocks from local CPU RAM over PCIe Gen4 (~20 GB/s)
    cpu_reload_ms = 0.0
    if cpu_reloaded_tokens > 0:
        cpu_bytes = cpu_reloaded_tokens * profile.kv_bytes_per_token
        cpu_reload_ms = 0.4 + (cpu_bytes / (20.0 * 1e9)) * 1000.0

    # Pulling cached blocks P2P from a peer's CPU RAM over RDMA/TCP
    p2p_pull_ms = 0.0
    if p2p_pulled_tokens > 0:
        p2p_bytes = p2p_pulled_tokens * profile.kv_bytes_per_token
        p2p_bw_bytes_s = max(profile.rdma_bandwidth_gbps * 0.5, 4.0) * 1e9
        p2p_pull_ms = 1.2 + (p2p_bytes / p2p_bw_bytes_s) * 1000.0

    base_launch_ms = 2.5
    return base_launch_ms + (compute_ms + tp_comm_ms) * contention + cpu_reload_ms + p2p_pull_ms


def compute_decode_tpot_ms(
    profile: GpuProfile,
    *,
    active_batch_size: int,
    active_kv_tokens: int,
    tp_size: int = 1,
    prefill_interference_tokens: int = 0,
    wide_ep_all2all_ms: float = 0.0,
) -> float:
    """Physics-based decode Time-Per-Output-Token (ms).

    Decode is HBM-bandwidth-bound: every token step streams weights + active KV cache.
    Co-located prefill tokens steal SMs and stall ongoing decode iterations (the core
    motivation for Milestone 5 P/D Disaggregation!).
    """
    tp = max(1, tp_size)
    batch = max(1, active_batch_size)
    weights_bytes = (profile.model_weights_gb * 1e9) / tp
    kv_read_bytes = max(1, active_kv_tokens) * profile.kv_bytes_per_token / tp
    bw_bytes_per_ms = (profile.hbm_bandwidth_gbps * 1e9) / 1000.0

    mem_ms = (weights_bytes + kv_read_bytes) / bw_bytes_per_ms
    # Mild batch compute overhead + TP AllReduce per decode step
    batch_overhead_ms = 0.35 * max(0, batch - 1)
    tp_comm_ms = (profile.num_layers * profile.allreduce_latency_ms * 0.5) if tp > 1 else 0.0

    # Prefill interference penalty (monolithic colocation stalls decode tokens!)
    interference_ms = 0.0
    if prefill_interference_tokens > 0:
        interference_ms = (
            prefill_interference_tokens
            * profile.flops_per_token_linear
            / (profile.fp16_tflops * 1e12 / 1000.0)
            * 0.28
        )

    return 1.2 + mem_ms + batch_overhead_ms + tp_comm_ms + interference_ms + wide_ep_all2all_ms


def compute_kv_transfer_ms(
    profile: GpuProfile,
    *,
    num_tokens: int,
    transport: str = "rdma",
) -> tuple[float, int]:
    """Compute P -> D KV tensor transfer latency (ms) and payload size in bytes."""
    kv_bytes = max(1, num_tokens) * profile.kv_bytes_per_token
    if transport == "rdma":
        bw_bytes_s = profile.rdma_bandwidth_gbps * 1e9
        base_rtt_ms = 0.6
    elif transport == "mlx_local":
        bw_bytes_s = 30.0 * 1e9
        base_rtt_ms = 0.5
    else:  # tcp
        bw_bytes_s = profile.tcp_bandwidth_gbps * 1e9
        base_rtt_ms = 4.5
    transfer_ms = base_rtt_ms + (kv_bytes / bw_bytes_s) * 1000.0
    return transfer_ms, kv_bytes
