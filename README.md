# distributed-llm-inference-from-scratch (`llmd-lite`)

A from-scratch, first-principles Python implementation of the **`llm-d`** distributed LLM inference serving architecture — featuring pluggable **Live Apple Silicon Metal (`mlx-lm`)** and **Calibrated GPU Cluster Simulator (`sim`)** worker backends sharing the exact same OpenAI HTTP/SSE, Prometheus `/metrics`, ZeroMQ `KVEvents`, and P→D KV transfer contracts.

---

## Why `llm-d`? (First Principles)

Traditional HTTP load balancers (round-robin, least-connections) fail catastrophically for LLM serving because **LLM requests are stateful, heterogeneous, and two-phase**:

1. **Prefix KV state lives on specific GPUs.** Routing a follow-up request to a GPU that doesn't hold its system prompt forces redundant $O(N^2)$ prefill recomputation — yet routing *blindly* by prefix cache alone causes **hot-spotting** where every concurrent request hammers one GPU.
2. **Worker queues destroy multi-tenant SLOs.** Once low-priority batch jobs sit inside a worker's FIFO queue, high-priority interactive requests get head-of-line blocked.
3. **Prefill and Decode fight over hardware.** Prefill is compute-bound ($O(N^2)$ attention); Decode is HBM memory-bandwidth-bound. Co-locating a 2,000-token prefill on a decoding GPU stalls ongoing streaming tokens (TPOT spikes).
4. **Hardware and traffic aren't uniform.** In heterogeneous pools (H100 + L40S), queue depth alone routes heavy prompts onto slower GPUs — and rolling model updates across disaggregated P/D pools corrupt outputs if `v1` Prefill pairs with `v2` Decode.

`llmd-lite` solves each of these problems cleanly across 6 modular milestones.

---

## System Architecture

```mermaid
flowchart LR
    Client["Client (OpenAI HTTP/SSE)"] -->|Bearer Token| Proxy["L7 Proxy\n(Trust Boundary + SSE)"]
    Proxy -->|"1. ext-proc Request\n(arrival + policy)"| EPP["Endpoint Picker (EPP)\n• 3-Tier Flow Control Gate\n• Filter → Score → Pick\n• Precise ZMQ KV Indexer\n• Online Latency Predictor\n• Disagg Profile Handler"]
    Proxy -.->|"4. ext-proc Response\n(TTFT/TPOT + slot release)"| EPP

    Proxy -->|"2. Route + x-prefiller-host-port"| Sidecar["Decode Routing Sidecar"]
    Sidecar -->|"Phase 1: max_tokens=1\ndo_remote_decode=True"| P["Prefill Worker (P)\n(sim or mlx-lm)"]
    P -->|"KVTransferParams\n(RDMA / TCP / MLX)"| Sidecar
    Sidecar -->|"Phase 2: do_remote_prefill=True\nSSE token stream"| D["Decode Worker (D)\n(sim or mlx-lm)"]

    P -.->|"ZMQ PUB KVEvents\n+ /metrics"| EPP
    D -.->|"ZMQ PUB KVEvents\n+ /metrics"| EPP
```

---

## The 6 Milestones

| Milestone | Module | Core Concepts Implemented | Runnable Experiment |
|---|---|---|---|
| **1. Proxy + EPP + Scheduler** | `proxy/`, `epp/data_layer.py`, `epp/scorers.py` | Decoupled L7 HTTP/SSE Proxy ↔ EPP (`ext-proc` on arrival & completion), async Prometheus `/metrics` poller, optimistic per-pod in-flight tracking, `Filter → Score → Pick` (`prefix-cache`, `queue`, `kv-util`, `token-load`, `latency`, `session-affinity`, `no-hit-lru`; `max-score` & `weighted-random`) | `experiments/01_routing_hotspotting.py` |
| **2. Multi-Tenant Flow Control** | `epp/flow_control.py`, `proxy/server.py` | Proxy trust-boundary header stripping/injection (`x-llm-d-inference-objective`, `x-llm-d-inference-fairness-id`), centralized saturation gate, 3-tier queue (**Priority Bands** → **DRR Tenant Fairness** → **FIFO/EDF**), priority preemption & shedding | `experiments/02_flow_control_isolation.py` |
| **3. Precise KV Cache & P2P** | `epp/kv_index.py`, `workers/kv_events.py` | Approximate char-heuristic LRU vs. Precise exact-tokenization + chained SHA-256 block hashing, real ZMQ PUB/SUB `KVEvents` (`BlockStored`, `BlockRemoved`, `AllBlocksCleared`) with Pod-Discovery multi-EPP sync, **Speculative Indexing (2.0s TTL)**, tiered HBM→CPU offload (`gpu=1.0`, `cpu=0.8`), CPU-to-CPU P2P pull on spillover | `experiments/03_precise_kv_and_p2p.py` |
| **4. Online Latency Predictor** | `predictor/online_predictor.py` | Online TTFT & TPOT gradient-boosted trees (NumPy GBDT default, optional `xgboost`), **stratified bucketing** by `(gpu_profile, prompt_len, load)`, continuous online retraining from streamed responses, automatic **heuristic fallback** when cold/unavailable | `experiments/04_latency_predictor_hetero.py` |
| **5. P/D Disaggregation + Sidecar** | `epp/disagg.py`, `sidecar/routing_sidecar.py` | `DisaggProfileHandler` (**Pick Decode first**) + `DisaggDecider` (skip Prefill when D caches prefix or prompt is below RDMA/TCP crossover), Decode Pod Routing Sidecar executing 2-phase `P (max_tokens=1, do_remote_decode=True) → KVTransferParams → D (do_remote_prefill=True)` | `experiments/05_pd_disaggregation.py` |
| **6. Day-2 Operations** | `autoscaler/`, `batch/`, `epp/scorers.py` | **SLO-Aware KEDA Autoscaler** ($s_{\text{raw}} = \max(\text{P90\_TTFT}/S_{\text{ttft}}, \text{P90\_TPOT}/S_{\text{tpot}})$, clamped at $C=2.0$, 45s moving average), **`DisaggregatedSet` Lockstep Revision Rollout** screener (blocks `v1 P ↔ v2 D`), OpenAI `/v1/batches` + gated async processor, **Wide-EP** (DP attention + EP experts) rank-aware routing | `experiments/06_day2_ops_autoscaling_rollout_wide_ep.py` |

---

## Quickstart

### 1. Install (Simulator + Full Test Suite — zero model downloads)

```bash
uv sync --extra dev
uv run pytest -v
```

### 2. Run All 6 Milestone Experiments (`--backend sim`)

```bash
for f in experiments/0*.py; do uv run python "$f"; done
```

Verified highlights from a local run:
- **Exp 01 (Hot-Spotting):** Prefix-only routing piles 100% of burst traffic onto 1 pod (`P90 TTFT = 1231ms`); Balanced Multi-Scorer spreads evenly (`25%` per pod, **`P90 TTFT = 301ms` — 4.1× faster**).
- **Exp 02 (Flow Control):** Proxy strips spoofed client headers; under a 14-request `BATCH` flood, `CRITICAL` achieves **4/4 success (0 shed)** while `BATCH` sheds cleanly (`429`) and DRR prevents noisy-tenant starvation.
- **Exp 03 (Precise ZMQ KV & P2P):** Independent `EPP-B` stays 100% synced via ZMQ Pod Discovery; GPU→CPU offload drops score from `1.00` to `0.86` while Approximate still hallucinates `1.00`; CPU-to-CPU P2P spillover cuts TTFT from **`18.7ms → 7.6ms` (2.5× faster)**.
- **Exp 04 (Heterogeneous GPU Trap):** Naive queue-depth routes heavy prompts to an idle `L40S` (`380.5ms TTFT`); Online Latency Predictor routes to a busy `H100` (**`173.5ms TTFT` — 2.2× faster**) and degrades gracefully to heuristic fallback when unavailable.
- **Exp 05 (P/D Disaggregation):** Disaggregating long prefills slashes Decode `P90 TPOT` from **`19.36ms → 8.56ms` (2.3× smoother)**, RDMA beats TCP by **17×** on 2048-token transfers, and `DisaggDecider` skips Prefill on both short and cached prompts.
- **Exp 06 (Day-2 Ops):** SLO autoscaler clamps spikes at `C=2.0` over a 45s MA; `DisaggregatedSet` completes a 50/50 `v1`/`v2` canary with **0 cross-revision violations**; `/v1/batches` pauses during interactive spikes and drains cleanly; Wide-EP routes to the optimal MoE expert DP rank.

### 3. Launch a Live Local Cluster (`--backend sim`)

```bash
# Monolithic 4-worker cluster
uv run llmd-lite demo --backend sim --mode monolithic --workers 4

# Or P/D disaggregated cluster (Prefill + Decode + Routing Sidecar + EPP + Proxy)
uv run llmd-lite demo --backend sim --mode pd_disagg --workers 4
```

Then send an OpenAI-compatible streaming request:

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-critical" \
  -d '{"model":"Qwen2.5-1.5B-Instruct","messages":[{"role":"user","content":"Explain P/D disaggregation"}],"max_tokens":32,"stream":true}'
```

### 4. Live Apple Silicon Metal Backend (`--backend mlx`)

Requires macOS on Apple Silicon (e.g., M4 Pro 48GB):

```bash
uv sync --extra mlx

# Monolithic live MLX worker + EPP + Proxy (real tokens, real SSE, real KV-cache reuse + ZMQ KVEvents)
uv run llmd-lite demo --backend mlx --mode monolithic --workers 1 \
  --model mlx-community/Qwen2.5-1.5B-Instruct-4bit

# Live P/D Disaggregation across two local MLX workers (real serialized KV handoff!)
uv run llmd-lite demo --backend mlx --mode pd_disagg \
  --model mlx-community/Qwen2.5-1.5B-Instruct-4bit
```

Optional XGBoost accelerator for Milestone 4 (otherwise uses the built-in zero-C-dependency NumPy GBDT):

```bash
uv sync --extra xgboost
```

### 5. Multi-Container Deployment (`docker-compose.yml`)

```bash
docker compose up --build
```

---

## Repository Structure

```text
src/llmd_lite/
├── protocol/      # OpenAI/ext-proc/KVEvent/KVTransfer schemas, tokenizer, chained block hashing
├── workers/       # GPU physics profiles, ZMQ PUB/SUB KVEvents, SimWorkerEngine, MlxWorkerEngine
├── epp/           # DataLayer (/metrics poller), Approx/Precise KV indexers, 3-tier FlowControl,
│                  # Filter->Score->Pick scorers, DisaggProfileHandler, EPP ext-proc RPC server
├── predictor/     # Online TTFT/TPOT predictor (NumPy GBDT / optional XGBoost) + stratified buffer
├── sidecar/       # Decode Pod Routing Sidecar (2-phase P -> D handoff)
├── proxy/         # Decoupled L7 HTTP/SSE Proxy + Trust Boundary header sanitization
├── autoscaler/    # SLO-aware KEDA control law (C=2.0, 45s MA) + DisaggregatedSet lockstep rollout
├── batch/         # OpenAI /v1/batches + saturation-gated async batch processor
├── cluster.py     # Local multi-server HTTP/ZMQ cluster harness
└── cli.py         # `llmd-lite` CLI (`worker`, `sidecar`, `epp`, `proxy`, `demo`)
experiments/       # 01 through 06 runnable milestone proof scripts
tests/             # Fast deterministic pytest unit + live HTTP/SSE/ZMQ integration suite
```

