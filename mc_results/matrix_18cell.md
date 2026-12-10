# Official 18-cell Monte Carlo grid

- N = 100,000 paths, seed `4150` (daily) / `4151` (weekly).
- Local vol = cubic-spline Dupire, with implied-vol fallback on the illegal cell.
- Control inside this grid: Black-Scholes European call on the same path.
- Shared Z within each case; constant vol and local vol use the same shocks.

| Case | Vol | Method | Price | SE | 95% CI | KO | y | rho | beta_cv | E[Y given alive] |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | constant | plain | 34.7663 | 0.3480 | [34.08, 35.45] | 25.30% | 1.000 | --- | --- | 46.54 |
| 1 | constant | antithetic | 35.0663 | 0.2347 | [34.61, 35.53] | 25.30% | 0.910 | --- | --- | 46.54 |
| 1 | constant | control_vanilla | 34.7658 | 0.3470 | [34.09, 35.45] | 25.30% | 0.995 | 0.074 | 0.016 | 46.54 |
| 1 | local | plain | 61.1195 | 0.4591 | [60.22, 62.02] | 24.80% | 1.000 | --- | --- | 81.28 |
| 1 | local | antithetic | 61.6396 | 0.2957 | [61.06, 62.22] | 24.80% | 0.830 | --- | --- | 81.28 |
| 1 | local | control_vanilla | 61.1024 | 0.4544 | [60.21, 61.99] | 24.80% | 0.979 | 0.143 | 0.050 | 81.28 |
| 2 | constant | plain | 115.0228 | 0.8312 | [113.39, 116.65] | 14.25% | 1.000 | --- | --- | 134.14 |
| 2 | constant | antithetic | 115.3010 | 0.5279 | [114.27, 116.34] | 14.25% | 0.807 | --- | --- | 134.14 |
| 2 | constant | control_vanilla | 115.0165 | 0.7653 | [113.52, 116.52] | 14.25% | 0.848 | 0.390 | 0.203 | 134.14 |
| 2 | local | plain | 195.0751 | 1.0217 | [193.07, 197.08] | 6.70% | 1.000 | --- | --- | 209.08 |
| 2 | local | antithetic | 195.1669 | 0.5740 | [194.04, 196.29] | 6.70% | 0.631 | --- | --- | 209.08 |
| 2 | local | control_vanilla | 194.8945 | 0.7498 | [193.42, 196.36] | 6.70% | 0.539 | 0.679 | 0.531 | 209.08 |
| 3 | constant | plain | 132.3609 | 0.8921 | [130.61, 134.11] | 9.93% | 1.000 | --- | --- | 146.95 |
| 3 | constant | antithetic | 131.6522 | 0.5557 | [130.56, 132.74] | 9.93% | 0.776 | --- | --- | 146.95 |
| 3 | constant | control_vanilla | 132.4632 | 0.8022 | [130.89, 134.04] | 9.93% | 0.809 | 0.437 | 0.245 | 146.95 |
| 3 | local | plain | 208.5870 | 1.0540 | [206.52, 210.65] | 4.30% | 1.000 | --- | --- | 217.97 |
| 3 | local | antithetic | 208.8858 | 0.5818 | [207.75, 210.03] | 4.30% | 0.609 | --- | --- | 217.97 |
| 3 | local | control_vanilla | 207.7719 | 0.7385 | [206.32, 209.22] | 4.30% | 0.491 | 0.714 | 0.571 | 217.97 |

## Extra: GBM barrier CV (RR + Broadie, outside the 18)

| Case | Price | SE | 95% CI | KO | y | rho | beta_cv |
|---|---:|---:|---|---:|---:|---:|---:|
| 1 | 34.5364 | 0.0822 | [34.38, 34.70] | 25.30% | 0.056 | 0.972 | 0.995 |
| 2 | 114.8460 | 0.7895 | [113.30, 116.39] | 14.25% | 0.902 | 0.313 | 0.765 |
| 3 | 131.7613 | 0.8441 | [130.11, 133.42] | 9.93% | 0.895 | 0.324 | 0.749 |

V* daily = 32.80, weekly = 39.71. Valid on constant vol only.
