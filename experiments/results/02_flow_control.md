## Experiment 02 — flow control under ~1.5x overload (2×H100, Llama-3.1-8B)

TTFT-SLO attainment and p90 TTFT (ms) per tenant:

| config | critical SLO | critical p90 | polite SLO | polite p90 | noisy SLO | batch shed | noisy share of std tokens |
|---|---|---|---|---|---|---|---|
| no flow control | 0.00 ± 0.00 | 25916 ± 455 | 0.00 ± 0.00 | 26722 ± 429 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.87 ± 0.00 |
| flow control, request-RR fairness | 0.77 ± 0.01 | 641 ± 62 | 1.00 ± 0.00 | 997 ± 26 | 1.00 ± 0.00 | 0.27 ± 0.02 | 0.87 ± 0.00 |
| flow control, token-DRR fairness | 0.75 ± 0.04 | 637 ± 28 | 1.00 ± 0.00 | 674 ± 37 | 1.00 ± 0.00 | 0.27 ± 0.02 | 0.87 ± 0.00 |
