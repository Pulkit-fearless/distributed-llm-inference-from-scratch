## Experiment 03 — KV index accuracy, event loss, P2P (4×H100, 80 req/s, 40k-token KV/pod)

### Part A — approximate vs precise

| variant | actual prefix hit | ghost hit | TTFT p50 (ms) | TTFT p90 (ms) | goodput (req/s) | reqs w/ P2P pull |
|---|---|---|---|---|---|---|
| approximate index | 0.87 ± 0.00 | 0.003 ± 0.000 | 18 ± 0 | 39 ± 1 | 78.2 ± 2.3 | 0.00 ± 0.00 |
| precise index | 0.91 ± 0.00 | 0.004 ± 0.000 | 17 ± 0 | 26 ± 0 | 82.6 ± 2.8 | 0.00 ± 0.00 |

### Part B — 5% KV-event loss

| variant | actual prefix hit | ghost hit | TTFT p50 (ms) | TTFT p90 (ms) | goodput (req/s) | reqs w/ P2P pull |
|---|---|---|---|---|---|---|
| 5% events dropped, no resync | 0.87 ± 0.01 | 0.002 ± 0.000 | 18 ± 0 | 39 ± 4 | 80.2 ± 1.7 | 0.00 ± 0.00 |
| 5% events dropped, gap resync | 0.91 ± 0.00 | 0.004 ± 0.000 | 17 ± 0 | 26 ± 1 | 81.8 ± 2.8 | 0.00 ± 0.00 |

### Part C — P2P pulls (extension of the routing study)

| variant | actual prefix hit | ghost hit | TTFT p50 (ms) | TTFT p90 (ms) | goodput (req/s) | reqs w/ P2P pull |
|---|---|---|---|---|---|---|
| least-request | 0.77 ± 0.00 | 0.000 ± 0.000 | 25 ± 1 | 54 ± 2 | 79.3 ± 0.9 | 0.00 ± 0.00 |
| least-request + P2P pull | 0.91 ± 0.00 | 0.000 ± 0.000 | 18 ± 0 | 25 ± 0 | 81.5 ± 1.0 | 0.55 ± 0.01 |
| llm-d default (precise), no P2P | 0.91 ± 0.00 | 0.004 ± 0.000 | 17 ± 0 | 26 ± 1 | 81.8 ± 2.7 | 0.00 ± 0.00 |

