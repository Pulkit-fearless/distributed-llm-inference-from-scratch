# distributed-llm-inference-from-scratch (`llmd-lite`)

A from-scratch Python re-implementation of the main ideas in [**llm-d**](https://github.com/llm-d/llm-d) — an
inference proxy + Endpoint Picker (EPP) with flow control, precise KV-cache-aware routing fed by KV events, an
online latency predictor, P/D disaggregation and SLO-aware autoscaling — built to *learn* how they work.

Two worker backends implement the same OpenAI/SSE + Prometheus + KV-event + KV-transfer contract:

* **`--backend mlx`** — real generation on Apple Silicon with `mlx-lm` (real tokens, real prompt-KV reuse, real
  P→D KV handoff between two engines on one Mac).
* **`--backend sim`** — an iteration-level GPU *simulator* (roofline step model + continuous batching + paged KV
  with prefix caching). All quantitative results come from running the **unchanged EPP code** against simulated
  pods on a **virtual clock** (discrete-event simulation). They are simulation results, not GPU measurements.

> Scope, stated up front: this is a learning project. Where it says "llm-d does X", the claim is linked to the
> upstream source; where it does something llm-d doesn't, it is labelled **extension**; where it simplifies, it
> is labelled **simplified**. The [Known limitations](#known-limitations) section lists what is missing.

---

## What is real, simulated, or an extension

| Feature | Live MLX | Sim / DES | Relation to llm-d |
|---|---|---|---|
| OpenAI `/v1/completions` + `/v1/chat/completions`, SSE streaming | ✅ real | ✅ | Same API shape as vLLM |
| Chat template + tokenizer shared by EPP and workers (`protocol/prompt.py`) | ✅ real HF chat template | regex fallback tokenizer | llm-d tokenizes in the router; same requirement |
| Chained block hashes seeded by model@revision(:LoRA) | ✅ | ✅ | Same idea as vLLM hashes + llm-d index keyed by model (**simplified** encoding) |
| Longest-prefix KV reuse on the worker | ✅ real (`PrefixKVStore`: copy + trim, feed suffix only) | ✅ paged blocks, refcounts, LRU | vLLM automatic prefix caching (**simplified**) |
| KV events `BlockStored/BlockRemoved/AllBlocksCleared` over ZMQ PUB/SUB, `(epoch, seq)` | ✅ | ✅ (in-process delivery in DES) | vLLM KV events (JSON here, msgpack upstream) |
| Gap / restart detection + `/kv/snapshot` resync | ✅ | ✅ | **Extension**; vLLM offers a replay socket instead |
| Precise KV index (GPU/CPU tiers, speculative entries) | ✅ | ✅ | llm-d precise prefix-cache producer (**simplified**) |
| Approximate prefix index (routing-history only) | – | ✅ | llm-d's default approximate producer (**simplified**) |
| Filter → Score → Pick, llm-d default weights (prefix 3, queue 2, kv 2) | ✅ | ✅ | llm-d Router default profile |
| Extra scorers: load-aware queue (running+waiting+in-flight credit), latency, no-hit-LRU | ✅ | ✅ | Latency scorer exists upstream (non-default); others **extension** |
| Flow control: priority bands → token-cost DRR → FCFS/EDF, leases with TTL | ✅ | ✅ | llm-d flow control (disabled by default upstream); leases are an **extension** needed because our proxy↔EPP protocol is not ext_proc |
| Saturation detector (utilization average, stale=saturated; or GIE v0.5 "no pod has headroom") | ✅ | ✅ | Both upstream variants, same defaults |
| Proxy ↔ EPP protocol | ✅ | ✅ (direct calls) | **ext_proc-inspired**, *not* ext_proc: two HTTP RPCs, not one bidirectional gRPC stream |
| Online latency predictor (NumPy GBDT / XGBoost), trained off the event loop | ✅ | ✅ | llm-d has a comparable predictor/latency scorer (**simplified**) |
| P/D: decode-first handler, prefix-based decider, routing sidecar (`max_tokens=1` → `kv_transfer_params`) | ✅ real KV handoff (filesystem, `mlx_local`) | ✅ (transfer = bytes / link BW) | llm-d disagg profile handler + routing sidecar; NIXL/RDMA is only **simulated** |
| Per-transport decider thresholds (RDMA vs TCP) | ✅ | ✅ | **Extension** (upstream: one `nonCachedTokens`) |
| Lockstep revision filter + refusing cross-revision KV | ✅ | ✅ | Models llm-d rollout screener + LWS `DisaggregatedSet` invariant (**simplified**, no LWS objects) |
| P2P KV pull from a peer's CPU tier | – | ✅ (simulated transfer) | llm-d has this as an **experimental** feature (NIXL); ours is a simulated HTTP-triggered model |
| DP-rank selection for wide-EP pods (load only) | – | ✅ | llm-d DP-rank routing (**simplified**); no expert-affinity routing |
| SLO-aware autoscaling (KEDA control law + HPA behaviour) | – | ✅ | llm-d's SLO-aware KEDA guide; driven from EPP-level signals |
| `/v1/batches` gated by saturation | ✅ | ✅ (HTTP sim) | **Extension** (illustrative) |

---

## Why llm-d? (first principles)

Plain L4/L7 load balancing (round-robin, least-connections) ignores three facts about LLM serving:

1. **Prompt KV lives on specific GPUs.** Re-sending a prompt prefix to a pod that does not hold its KV recomputes
   it (prefill FLOPs grow ~linearly with uncached tokens; attention adds a quadratic term at long contexts).
   Routing *only* on cache affinity concentrates load, so cache and load must be traded off.
2. **Queues decide tail latency.** Once a request sits in a model server's FIFO, nobody can reorder it. Holding
   excess requests in the router lets priority and fairness still apply.
3. **Prefill and decode stress different resources inside the same iterations.** Prefill chunks are compute-bound;
   decode is bound by reading weights + KV from HBM. In continuous batching they share iterations, so a long prompt
   chunk slows every decoding sequence in that step. Disaggregation separates them; so, partly, does a smaller
   chunked-prefill budget.

---

## Architecture

```mermaid
flowchart TB
    Client["Clients<br/>(OpenAI HTTP / SSE)"] -->|"Bearer key"| Proxy["L7 Proxy<br/>trust boundary, SSE,<br/>proxy-side TTFT/TPOT"]
    Batch["/v1/batches<br/>processor"] --> Proxy
    subgraph EPP["Endpoint Picker (EPP)"]
        direction TB
        FC["Flow control<br/>gate, bands, token DRR,<br/>leases + TTL"]
        Sched["Filter, Score, Pick<br/>+ decode-first P/D handler"]
        DL["Data layer<br/>/metrics every 50 ms"]
        KVI["Precise KV index<br/>gap detection + resync"]
        Pred["Latency predictor"]
        FC -->|"admitted (lease)"| Sched
        DL -->|"saturation signal"| FC
        DL --> Sched
        KVI --> Sched
        Pred --> Sched
    end
    subgraph Pool["Serving pool (sim or mlx)"]
        direction TB
        W["Monolithic workers"]
        Sidecar["Decode sidecar"]
        P["Prefill worker"]
        D["Decode worker"]
        Sidecar -->|"phase 1: max_tokens=1"| P
        Sidecar -->|"phase 2: kv_transfer_params"| D
        P ==>|"KV transfer"| D
    end
    Proxy -->|"1 · /epp/request"| FC
    Sched -->|"2 · route decision<br/>(target URL, prefiller header)"| Proxy
    Proxy -->|"3 · monolithic route"| W
    Proxy -->|"3 · P/D route"| Sidecar
    Proxy -.->|"4 · /epp/response<br/>release lease"| FC
    Proxy -.->|"4 · /epp/response<br/>latency samples"| Pred
    Pool -.->|"ZMQ KV events"| KVI
    Pool -.->|"/metrics"| DL
    FC -.->|"saturation (pause)"| Batch
    EPP -.->|"pool P90 TTFT/TPOT<br/>(proxy-measured) + queue"| Auto["SLO autoscaler<br/>(KEDA law)"]
```

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant X as Proxy
    participant E as EPP
    participant S as Decode sidecar
    participant P as Prefill
    participant D as Decode
    C->>X: POST /v1/chat/completions
    Note over X: strip router-owned headers, inject tenant objective/fairness id
    X->>E: /epp/request (messages, objective, fairness id, SLO)
    Note over E: render+tokenize once → gate (lease) → pick D first → decider → pick P (same revision)
    E-->>X: target = sidecar, x-llm-d-prefiller-host-port
    X->>S: stream=True
    alt remote prefill
        S->>P: max_tokens=1, do_remote_decode
        P-->>S: kv_transfer_params (first token, namespace, blocks)
        S->>D: do_remote_prefill + kv_transfer_params
        P->>D: KV transfer
    else skip prefill (short / cached on D)
        S->>D: forward
    end
    D-->>X: SSE tokens (proxy timestamps first/last token)
    X-->>C: SSE tokens
    X->>E: /epp/response (release lease, e2e & dispatch TTFT, TPOT)
```

---

## Quickstart

```bash
uv sync --extra dev
uv run pytest -q                     # unit + HTTP/ZMQ integration + DES tests (MLX tests skip without the extra)
uv run ruff check .
```

Re-run the experiments (each writes `experiments/results/<name>.{md,json}`; cells run in parallel processes):

```bash
for f in experiments/0[1-8]*.py; do uv run python "$f"; done
uv sync --extra mlx && uv run python experiments/00_calibrate_roofline_mlx.py   # Apple Silicon only
```

Live clusters:

```bash
uv run llmd-lite demo --backend sim --mode monolithic --workers 4      # time-scale 1.0 = real time
uv run llmd-lite demo --backend sim --mode pd_disagg --workers 4
uv sync --extra mlx
uv run llmd-lite demo --backend mlx --mode monolithic --workers 1 --model mlx-community/Qwen2.5-1.5B-Instruct-4bit
uv run llmd-lite demo --backend mlx --mode pd_disagg --model mlx-community/Qwen2.5-1.5B-Instruct-4bit

curl -N http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer sk-critical" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Explain P/D disaggregation"}],"max_tokens":32,"stream":true}'
```

`docker compose up --build` starts a simulated P/D deployment (prefill, decode + sidecar, EPP, proxy).

---

## Methodology

**Simulator (`workers/gpu_profiles.py`, `workers/sim_engine.py`).** Each simulated pod runs one step loop (per DP
rank). Every iteration schedules running sequences first (1 token per decoding sequence, continuing chunked
prefills), then admits waiting ones FCFS, under a token budget (`max_batched_tokens`, default 2048) and
`max_num_seqs` (64). The iteration time is a roofline:
`max(FLOPs / (peak·MFU), bytes / (BW·MBU)) + overhead`, with FLOPs = `2·params·tokens + 4·layers·d_model·Σcontext`
and bytes = weights + KV read + KV written. KV memory is paged (16-token blocks) with automatic prefix caching
(refcounted, LRU-evictable cached blocks, CPU offload tier, recompute preemption). Consequences such as
prefill/decode interference, memory-bound decode and compute conservation for concurrent prefills **emerge**;
they are asserted in `tests/test_milestone5_pd_disaggregation.py`.

**Assumptions (not measurements).** Peak FLOPS / bandwidth are vendor spec-sheet numbers (H100 SXM 989 TFLOPS /
3.35 TB/s, L40S 362 TFLOPS / 864 GB/s); MFU = 0.5, MBU = 0.8, 1 ms per-iteration overhead for the datacenter GPUs
are assumptions. Model shapes are real (Llama-3.1-8B: 32 layers, 8 KV heads, 128 KiB KV per token). KV transfer =
RTT + bytes / link bandwidth (45 GB/s RDMA, 2.5 GB/s TCP), with no contention. Nothing is calibrated against GPUs. Experiment 00
fits the step model to live MLX measurements on an M4 Pro at batch size 1; it is written but not yet run (see Results).
Even when run, it would validate the model's shape on one device and would not calibrate the GPU profiles.

**Discrete-event harness (`sim/des.py`, `sim/virtual_loop.py`).** The production asyncio code — EPP, flow control,
scorers, data layer, KV index, predictor — runs unchanged on an event loop whose clock jumps to the next timer, so
GPU work, queueing, TTLs, metric staleness and timeouts share one clock, runs are deterministic, and an hour of
traffic simulates in minutes. A coroutine per request plays the proxy/sidecar. The EPP only sees what it would in
production: metrics *sampled* every 50 ms (llm-d's default; experiment 01B also uses 1 s + 0.5 s lag), KV events
after 2 ms (optionally dropped), its own leases.

**Workloads.** Shared-prefix multi-turn chat (Zipf-popular system prompts, 2–6 turns that resend the conversation
including previous answers, lognormal lengths, think time) and open-loop Poisson streams of independent requests.
Every table reports mean ± sample std over seeds 1–3, with warm-up excluded. Goodput = requests/s meeting both
the TTFT and TPOT SLO.

**Baselines.** random (kube-proxy Service), round-robin, least-request (Envoy-style, on in-flight counts),
prefix-only, llm-d's default profile with the approximate and with the precise prefix index, and this project's
`llmd-lite` profile (`epp/profiles.py`).

---

## Results

All numbers below come from `experiments/results/*.md`, produced by the scripts in `experiments/` (DES, virtual
clock, mean ± sample std over seeds 1–3). They are **simulation results** under the assumptions above.

**01 — Routing (4×H100, shared-prefix chat; SLO TTFT 500 ms / TPOT 50 ms).**

| req/s | policy | goodput (req/s) | TTFT p90 (ms) | prefix hit | max pod share |
|---|---|---|---|---|---|
| 100 | random | 99.4 ± 2.8 | 57 ± 4 | 0.78 | 0.26 |
| 100 | least-request | 99.9 ± 3.9 | 52 ± 1 | 0.78 | 0.26 |
| 100 | prefix-only | 71.8 ± 21.5 | 1810 ± 1938 | 0.92 | 0.46 |
| 100 | llm-d default (precise prefix) | 100.4 ± 1.3 | 24 ± 2 | 0.91 | 0.31 |
| 100 | llmd-lite | 98.6 ± 4.7 | 25 ± 3 | 0.92 | 0.34 |
| 140 | random | 95.8 ± 6.0 | 1153 ± 293 | 0.78 | 0.26 |
| 140 | least-request | 97.9 ± 21.0 | 787 ± 291 | 0.78 | 0.25 |
| 140 | llm-d default (approx prefix) | 124.1 ± 15.6 | 388 ± 354 | 0.83 | 0.26 |
| 140 | llm-d default (precise prefix) | 110.1 ± 25.3 | 1081 ± 1056 | 0.91 | 0.31 |
| 140 | llmd-lite | 140.7 ± 1.7 | 31 ± 5 | 0.91 | 0.28 |

* At ≤100 req/s every policy meets the SLO; cache-aware routing roughly halves p90 TTFT (prefix hit 0.91 vs 0.78).
  Prefix-only routing hot-spots (one pod gets ~46% of requests).
* Near capacity (140 req/s), `llmd-lite` keeps goodput at the offered load. The difference vs llm-d's default is the
  queue signal: running + waiting + in-flight credit instead of the scraped waiting queue only.
* With stale metrics (1 s scrape + 0.5 s lag, 100 req/s), llm-d default p90 TTFT goes 24 → 269 ± 332 ms; `llmd-lite`
  stays at 23 ± 1 ms because the in-flight credit comes from the EPP's own dispatches. Least-request (also on EPP
  state) is unaffected too.

**02 — Flow control under sustained overload (2×H100, four tenants).** Without flow control, every tenant waits in
the model servers' FIFOs: critical p90 TTFT 25.9 ± 0.5 s, 0% of critical requests meet the 500 ms SLO. With flow control:
critical p90 0.64 s (75% within 500 ms), polite and noisy standard tenants 100% within their 3 s SLO, and the batch
band absorbs the overload (27% shed after the 30 s queue TTL). Token-cost DRR vs request round-robin: the polite
tenant's p90 TTFT drops 997 → 674 ms; total token shares are unchanged because both standard flows are eventually
served (DRR changes order, not totals, unless a flow is persistently backlogged).

**03 — KV index (4×H100, 40k-token KV per pod, 80 req/s).** Precise vs approximate index: prefix hit 0.91 vs 0.87,
p90 TTFT 26 vs 39 ms. With 5% of KV events dropped, gap detection + snapshot resync keeps the hit rate at 0.91, versus 0.87
without resync. P2P (extension): cache-oblivious least-request routing plus CPU-tier P2P pulls recovers the hit
rate (0.77 → 0.91) and p90 TTFT (54 → 25 ms) of cache-aware routing.

**04 — Heterogeneous pool (2×H100 + 2×L40S, 50 req/s).** llm-d default 45.9 ± 1.8 req/s goodput; `llmd-lite` 43.2 ±
0.9; `llmd-lite` without the latency scorer 41.9 ± 0.1; `llmd-lite` with latency weight 4: 47.5 ± 1.3 (on par with the
default, still higher p90 TTFT 107 vs 91 ms). Interpretation: running-request counts are not comparable across GPU
types; the scraped *waiting* queue is implicitly capacity-normalised. The learned latency signal needs more weight
to handle a mixed pool. The default weight was left at 1, because tuning defaults on the evaluation workload would be circular.

**05 — P/D vs monolithic (4×H100, ~3k-token prompts, ~256 output tokens).**

| req/s | config | goodput (TTFT≤2 s, TPOT≤25 ms) | TTFT p90 (ms) | TPOT p90 (ms) |
|---|---|---|---|---|
| 12 | mono-4, chunk budget 2048 | 12.2 ± 0.5 | 215 ± 3 | 13.5 ± 0.3 |
| 12 | mono-4, chunk budget 512 | 12.2 ± 0.5 | 209 ± 2 | 11.2 ± 0.2 |
| 12 | P/D 2P+2D RDMA | 12.2 ± 0.5 | 413 ± 41 | 10.0 ± 0.2 |
| 12 | P/D 1P+3D RDMA | 0.0 | 24195 ± 3525 | 8.6 ± 0.1 |
| 18 | mono-4, chunk budget 2048 | 18.0 ± 0.4 | 259 ± 4 | 20.4 ± 1.2 |
| 18 | mono-4, chunk budget 512 | 18.2 ± 0.5 | 280 ± 5 | 13.9 ± 0.2 |
| 18 | P/D 2P+2D RDMA | 17.4 ± 0.5 | 1635 ± 393 | 11.8 ± 0.1 |
| 18 | P/D 2P+2D TCP | 16.8 ± 1.3 | 1812 ± 411 | 11.8 ± 0.2 |

P/D lowers and stabilises TPOT (1.7× lower p90 than monolithic with budget 2048 at 18 req/s), but costs TTFT: an extra hop,
the KV transfer, and only half the GPUs doing prefill. A smaller chunk budget gets most of the TPOT gain without the
TTFT cost at these loads. The P:D ratio matters: 1P+3D is prefill-starved above 6 req/s. Under this relaxed SLO, P/D does
not win on goodput; it should win only when the TPOT SLO is tight. The script now also reports goodput at TPOT ≤ 12 ms,
but that column has **not been re-run yet**. Analytic KV transfer for a 3k-token prompt (393 MB): 8.8 ms RDMA vs
158 ms TCP.

**07 — Weight sensitivity (120 req/s).** Goodput has a cliff. Whenever the prefix weight exceeds the queue weight, routing
hot-spots and goodput falls from ~120 to ~80–85 req/s. llm-d's default (prefix 3 / queue 2) is one step from the edge.
With an absolute `1/(1+load/4)` queue transform, the safe region nearly disappears: prefix 3 fails at every queue weight ≤ 4.
Score compression at high load is the cause. Best cell: load signal with min-max, prefix 3 / queue 4: 123.2 ± 0.9.

**08 — Lockstep P/D rollout (50/50 canary, 600 requests).** With the revision filter: 0 cross-revision P/D pairs.
Without it: 291 ± 5 of 600. All 291 KV transfers were refused by the decode pods' namespace check, so the requests
recompute their KV instead of silently using v1 KV on v2 weights.

**Not yet produced:** experiment 06 (autoscaling on a ramp with 100 s warm-up: llm-d control law vs naive ratio rule
vs worker-side signal vs static) and experiment 00 (MLX roofline calibration). Both scripts are in `experiments/`, but
their runs were stopped before finishing, so this README reports no numbers for them. The autoscaling control law
itself is covered by exact-value tests in `tests/test_milestone6_scaling_rollouts.py`, and the MLX correctness claims by
`tests/test_milestone5_pd_disaggregation.py` (run on an M4 Pro).

---

## Corrections relative to earlier versions of this project

* The KV-cache hit path was keyed on the *full* prompt while every prefix block was advertised (ghost hits);
  MLX re-fed the whole prompt on top of a populated cache; P/D decode re-fed the prompt and dropped the prefill's
  token. All fixed and covered by live-MLX tests (`cached == uncached` and P/D output identical to a single-engine
  reference, token by token).
* Flow-control slots could leak when the completion RPC was lost; the queue only drained on releases; a timeout
  racing an admission could leak a slot. Replaced with leases + TTL, a periodic dispatcher, a single
  QUEUED→ADMITTED|SHED transition, and an estimate of admitted-but-unrouted requests in the gate.
* "Calibrated" simulator coefficients (e.g. a hard-coded 0.28 decode-interference factor) are gone; interference
  now emerges from the iteration model. Old experiment numbers that came from those coefficients were removed.
* Removed request-supplied MoE "expert affinity" routing (experts are chosen per token, per layer, at runtime).

## Fidelity notes (with sources)

* **Headers** follow the current llm-d Router: `x-llm-d-inference-objective`, `x-llm-d-inference-fairness-id`,
  `x-llm-d-slo-ttft-ms` / `x-llm-d-slo-tpot-ms`, `x-llm-d-disagg-revision` (router-owned), `x-llm-d-prefiller-host-port`
  ([consts.go](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/metadata/consts.go),
  [request constants](https://github.com/llm-d/llm-d-router/blob/main/pkg/common/request/constants.go)).
  Deprecated `x-gateway-*` / `x-prefiller-host-port` aliases are stripped at the proxy too.
* **Saturation**: current llm-d averages per-endpoint `max(waiting/5, kv/0.8)` with stale metrics scored 1
  ([utilization detector](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization/README.md));
  GIE ≤ v0.5 used "saturated iff no pod has headroom"
  ([saturationdetector.go](https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/release-0.5/pkg/epp/saturationdetector/saturationdetector.go)).
  Both are implemented (`policy="utilization" | "headroom"`).
* **Default scorers**: queue ×2, kv-cache-utilization ×2, prefix-cache ×3, max-score picker
  ([defaults.go](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/config/loader/defaults.go)).
* **P/D**: decode first, prefill stage only if `prefix-based-pd-decider` approves (uncached tokens ≥ threshold)
  ([disagg README](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/framework/plugins/scheduling/profilehandler/disagg/README.md)).
* **P2P KV sharing** exists upstream as an experimental feature (CPU tier → CPU tier over NIXL, source chosen by the
  router) ([doc](https://github.com/llm-d/llm-d/blob/main/docs/architecture/kv-management/p2p-kv-cache-sharing.md)).
  Ours models the idea with a simulated transfer.
* **Autoscaling**: the C = 2.0 clamp and 45 s smoothing *are* llm-d's, together with a 0.40–0.55 hysteresis band,
  ready-replica credit and asymmetric HPA behaviour
  ([slo-aware-keda.md](https://github.com/llm-d/llm-d/blob/main/docs/architecture/autoscaling/slo-aware-keda.md)).
  The previous version here implemented only the clamp + window with a ~1.0 threshold (closer to HPA's ratio rule);
  that rule is now kept only as the `LatencyRatioAutoscaler` baseline.
* **DisaggregatedSet** is a real Kubernetes SIG Apps / LWS API used by llm-d for P/D rollouts
  ([doc](https://github.com/llm-d/llm-d/blob/main/docs/architecture/model-server-orchestration/disaggregatedset.md));
  `DisaggregatedSetController` here only models its routing invariant.
* **ext_proc**: GIE's EPP is an Envoy ext_proc gRPC server (one bidirectional stream per request). This project's
  proxy↔EPP protocol is ext_proc-*inspired*: two HTTP calls, hence leases with a TTL.

## Known limitations

* **Simulated numbers are not GPU measurements.** Datacenter GPU efficiencies are assumptions; there is no network
  contention, no CUDA-graph/kernel effects, no speculative decoding, no MoE all-to-all, no real NIXL/RDMA.
* **Live MLX is batch size 1.** One generation at a time per engine (on a dedicated thread). There is therefore no
  prefill/decode interference on MLX, and live MLX P/D demonstrates correctness of the handoff, not a TPOT gain.
  The MLX "transfer" goes through the local filesystem.
* **Multiple EPP replicas** share KV-index state only through the workers' event streams. Flow-control queues,
  leases/in-flight counts, speculative index entries, session tables and predictor state are **per replica**, so
  saturation and fairness are per-EPP approximations in an active-active deployment (upstream offers optional
  cross-replica in-flight sync and active-passive leader election).
* **Leases are a TTL safety net, not lifecycle-bound**: a lost completion holds a slot until the TTL (default 300 s,
  above the proxy timeout); real ext_proc doesn't have this failure mode.
* **Scorer weights are configuration.** Experiment 07 shows how sensitive outcomes are; none of the weights is
  "optimal" outside these simulated workloads.
* The regex tokenizer (sim) is not a real tokenizer; the per-transport decider threshold and the snapshot resync
  endpoint are this project's extensions; Docker/compose only covers the simulator.

---

## Repository structure

```text
src/llmd_lite/
├── protocol/    # wire types, header names, prompt rendering/tokenization, chained block hashing
├── workers/     # roofline profiles, sim iteration engine, MLX engine, prefix store, ZMQ KV events
├── epp/         # data layer, KV indexes, flow control, scorers/profiles, P/D handler, EPP server
├── predictor/   # online TTFT/TPOT predictor (NumPy GBDT / optional XGBoost)
├── sidecar/     # decode-pod routing sidecar (2-phase P→D)
├── proxy/       # L7 proxy: trust boundary, SSE, proxy-side latency measurement, lease release
├── autoscaler/  # llm-d SLO-aware KEDA control law (+ naive baseline), lockstep rollout model
├── batch/       # /v1/batches processor gated by saturation
├── sim/         # virtual-time event loop, DES cluster harness, workloads
├── clock.py     # one clock for everything (monotonic or virtual)
├── cluster.py   # local real-HTTP/ZMQ cluster harness
└── cli.py       # llmd-lite worker | sidecar | epp | proxy | demo
experiments/     # 00 MLX calibration, 01-08 DES experiments, results/ (generated)
tests/           # unit, invariant (leaks, races, resync, revision safety, cache correctness), HTTP/ZMQ, MLX
```
