# distributed-llm-inference-from-scratch (`llmd-lite`)

A from-scratch, first-principles Python implementation of the **`llm-d`** distributed LLM inference serving architecture — featuring pluggable **Live Apple Silicon Metal (`mlx-lm`)** and **Calibrated GPU Cluster Simulator (`sim`)** worker backends sharing the exact same OpenAI HTTP/SSE, Prometheus `/metrics`, ZeroMQ `KVEvents`, and P→D KV transfer contracts.

---

## Why `llm-d`? (First Principles)

Traditional HTTP load balancers (round-robin, least-connections) fail catastrophically for LLM serving because **LLM requests are stateful, heterogeneous, and two-phase**:

1. **Prefix KV state lives on specific GPUs.** Routing a follow-up request to a GPU that doesn't hold its system prompt forces redundant $O(N^2)$ prefill recomputation — yet routing *blindly* by prefix cache alone causes **hot-spotting** where every concurrent request hammers one GPU.
2. **Worker queues destroy multi-tenant SLOs.** Once low-priority batch jobs sit inside a worker's FIFO queue, high-priority interactive requests get head-of-line blocked.
3. **Prefill and Decode fight over hardware.** Prefill is compute-bound ($O(N^2)$ attention); Decode is HBM memory-bandwidth-bound. Co-locating a 2,000-token prefill on a decoding GPU stalls ongoing streaming tokens (TPOT spikes).
4. **Hardware and traffic aren't uniform.** In heterogeneous pools (H100 + L40S), queue depth alone routes heavy prompts onto slower GPUs — and rolling model updates across disaggregated P/D pools corrupt outputs if `v1` Prefill pairs with `v2` Decode.

`llmd-lite` addresses each of these bottlenecks through a decoupled control plane, cache- and latency-aware routing, disaggregated execution, and SLO-driven operations.

---

## System Architecture

### Control Plane, Serving Plane & Day-2 Operations

```mermaid
flowchart TB
    subgraph Ingress["Ingress & Workload Layer"]
        Client["Clients<br/>(OpenAI HTTP / SSE)"]
        Batch["Gated Async Batch Processor<br/>(/v1/batches, saturation-gated)"]
        Proxy["L7 Inference Proxy<br/>(Trust Boundary Strip/Inject + SSE)"]
    end

    subgraph Control["Control Plane — Endpoint Picker (EPP)"]
        FC["3-Tier Flow Control Gate<br/>(Priority Bands → DRR Fairness → FIFO/EDF)"]
        Sched["Scheduler Pipeline<br/>(Filter → Score → Pick + Disagg Decider)"]
        KVI["Precise KV Indexer<br/>(Chained Hashes • GPU/CPU Tiers • 2s Speculative TTL)"]
        DL["Data Layer<br/>(Pod Discovery + Async /metrics Poller)"]
        Pred["Online Latency Predictor<br/>(Stratified GBDT/XGBoost + Heuristic Fallback)"]
    end

    subgraph Serving["Serving Plane — Pluggable Backends (sim | mlx-lm)"]
        subgraph PPool["Prefill Pool (Compute-Bound)"]
            P["Prefill Worker (P)<br/>GPU HBM + CPU Offload"]
        end
        subgraph DPod["Decode Pod (Memory-BW-Bound)"]
            Sidecar["Decode Routing Sidecar<br/>(2-Phase Coordinator / Bypass)"]
            D["Decode Worker (D)<br/>GPU HBM + CPU Offload"]
        end
    end

    subgraph Day2["Day-2 Operations"]
        Auto["SLO-Aware Autoscaler<br/>(P90 TTFT/TPOT • C=2.0 • 45s MA)"]
        Rollout["DisaggregatedSet Controller<br/>(Lockstep v1/v2 Rollout Screener)"]
    end

    Client -->|"Bearer API Key"| Proxy
    Batch -->|"objective=batch<br/>(pauses on saturation)"| Proxy

    Proxy -->|"1. ext-proc Request<br/>(arrival + sanitized headers)"| FC
    FC --> Sched
    KVI --> Sched
    DL --> Sched
    Pred --> Sched
    Proxy -.->|"4. ext-proc Response<br/>(slot release + TTFT/TPOT feedback)"| Pred
    Proxy -.->|"slot release"| FC

    Proxy -->|"2. Route + x-prefiller-host-port<br/>(or direct if skip_prefill)"| Sidecar
    Sidecar -->|"Phase 1: max_tokens=1<br/>do_remote_decode=True"| P
    P -.->|"KVTransferParams handle"| Sidecar
    P ==>|"Direct KV Tensor Transfer (RDMA / TCP / MLX)<br/>& CPU-to-CPU P2P Pull"| D
    Sidecar -->|"Phase 2: do_remote_prefill=True<br/>(or local prefill bypass)"| D
    D -->|"3. SSE Token Stream"| Proxy

    P -.->|"ZMQ PUB KVEvents"| KVI
    D -.->|"ZMQ PUB KVEvents"| KVI
    P -.->|"/metrics"| DL
    D -.->|"/metrics"| DL

    DL -.->|"P90 TTFT / TPOT"| Auto
    Rollout -.->|"RevisionLockstepFilter<br/>(blocks v1 P ↔ v2 D)"| Sched
```

### Request & 2-Phase P/D Lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant X as L7 Proxy
    participant E as EPP (FlowControl + Scheduler)
    participant S as Decode Sidecar
    participant P as Prefill Worker (P)
    participant D as Decode Worker (D)

    C->>X: POST /v1/chat/completions (Bearer key)
    Note over X: Strip spoofed headers &<br/>inject verified objective/fairness-id
    X->>E: ext-proc Request Arrival
    Note over E: 1. Saturation Gate & 3-Tier Queue<br/>2. Pick D first → Check Decider<br/>3. Lockstep-filter P (same revision)
    E-->>X: Target = Sidecar (+ x-prefiller-host-port if P/D)

    X->>S: Forward request + routing headers
    alt Remote Prefill Needed (uncached & above RDMA/TCP crossover)
        S->>P: Phase 1: max_tokens=1, do_remote_decode=True
        P-->>S: KVTransferParams (transfer_id, block_hashes)
        S->>D: Phase 2: do_remote_prefill=True + KVTransferParams
        P->>D: Direct KV Tensor Transfer (RDMA / TCP / MLX safetensors)
    else Prefix Cached on D or Short Prompt (skip_prefill=True)
        S->>D: Forward directly (bypass P)
    end

    D-->>X: Stream SSE tokens
    X-->>C: Stream SSE tokens
    X-->>E: ext-proc Response Complete (release slot + train TTFT/TPOT predictor)
    P-->>E: ZMQ BlockStored / BlockRemoved
    D-->>E: ZMQ BlockStored / BlockRemoved
```

---

## Quickstart

### 1. Install (Simulator + Full Test Suite — zero model downloads)

```bash
uv sync --extra dev
uv run pytest -v
```

### 2. Run the Experiments (`--backend sim`)

```bash
for f in experiments/0*.py; do uv run python "$f"; done
```

Verified highlights from a local run:
- **Exp 01 (`01_routing_hotspotting.py`):** Prefix-only routing piles 100% of burst traffic onto 1 pod (`P90 TTFT = 1231ms`); Balanced Multi-Scorer spreads evenly (`25%` per pod, **`P90 TTFT = 301ms` — 4.1× faster**).
- **Exp 02 (`02_flow_control_isolation.py`):** Proxy strips spoofed client headers; under a 14-request `BATCH` flood, `CRITICAL` achieves **4/4 success (0 shed)** while `BATCH` sheds cleanly (`429`) and DRR prevents noisy-tenant starvation.
- **Exp 03 (`03_precise_kv_and_p2p.py`):** Independent `EPP-B` stays 100% synced via ZMQ Pod Discovery; GPU→CPU offload drops score from `1.00` to `0.86` while Approximate still hallucinates `1.00`; CPU-to-CPU P2P spillover cuts TTFT from **`18.7ms → 7.6ms` (2.5× faster)**.
- **Exp 04 (`04_latency_predictor_hetero.py`):** Naive queue-depth routes heavy prompts to an idle `L40S` (`380.5ms TTFT`); Online Latency Predictor routes to a busy `H100` (**`173.5ms TTFT` — 2.2× faster**) and degrades gracefully to heuristic fallback when unavailable.
- **Exp 05 (`05_pd_disaggregation.py`):** Disaggregating long prefills slashes Decode `P90 TPOT` from **`19.36ms → 8.56ms` (2.3× smoother)**, RDMA beats TCP by **17×** on 2048-token transfers, and `DisaggDecider` skips Prefill on both short and cached prompts.
- **Exp 06 (`06_day2_ops_autoscaling_rollout_wide_ep.py`):** SLO autoscaler clamps spikes at `C=2.0` over a 45s MA; `DisaggregatedSet` completes a 50/50 `v1`/`v2` canary with **0 cross-revision violations**; `/v1/batches` pauses during interactive spikes and drains cleanly; Wide-EP routes to the optimal MoE expert DP rank.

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

Optional XGBoost accelerator for the online latency predictor (otherwise uses the built-in zero-C-dependency NumPy GBDT):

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
experiments/       # Runnable scripts demonstrating routing, flow control, KV/P2P, predictor, P/D, Day-2 ops
tests/             # Fast deterministic pytest unit + live HTTP/SSE/ZMQ integration suite
```

