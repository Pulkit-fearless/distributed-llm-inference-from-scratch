## Experiment 08 — lockstep P/D rollout, 50/50 canary, 600 requests

| variant | P/D requests | cross-revision P/D pairs | KV transfers refused | v2 traffic share |
|---|---|---|---|---|
| lockstep filter (default) | 600 ± 0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.50 ± 0.00 |
| no lockstep filter (ablation) | 600 ± 0 | 291.0 ± 5.3 | 291.0 ± 5.3 | 0.50 ± 0.00 |
