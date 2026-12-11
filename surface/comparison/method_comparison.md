# Surface interpolation comparison: provisional_current_quotes

Input: `spx_vol_surface_inputs_2026-11-18.csv` (SHA-256 `6b6d10b4a754b399...`).
Both methods use the same consolidated quotes, tanh expiry fits, rate/dividend assumptions, and evaluation grid.
The current quote set is provisional until revised data and teammate Monte Carlo prices are supplied.

## Surface diagnostics

| Method | IV fit RMSE | Calendar violations | Strike convexity violations | Invalid local variance cells |
|---|---:|---:|---:|---:|
| pchip | 0.0072 | 0 | 0 | 0 |
| cubic_spline | 0.0072 | 1 | 0 | 1 |

The quoted RMSE is in volatility units. Calendar, strike convexity, and local-vol checks use the same maturity/moneyness grid.
Cubic-spline cells with invalid local variance are shaded gray in its local-volatility plot and raise `ValueError` through `sigma_loc(t, S)`.

## Representative local volatility

| Days | Spot / S0 | PCHIP | Cubic spline | Cubic - PCHIP |
|---:|---:|---:|---:|---:|
| 30 | 1.00 | 0.17980 | 0.18220 | 0.00240 |
| 30 | 1.05 | 0.13438 | 0.13467 | 0.00029 |
| 30 | 1.15 | 0.17844 | 0.18522 | 0.00678 |
| 30 | 1.25 | 0.44899 | 0.59994 | 0.15095 |
| 93 | 1.00 | 0.17916 | 0.18369 | 0.00453 |
| 93 | 1.05 | 0.14549 | 0.14938 | 0.00389 |
| 93 | 1.15 | 0.12653 | 0.13177 | 0.00523 |
| 93 | 1.25 | 0.16532 | 0.17925 | 0.01393 |
| 149 | 1.00 | 0.20166 | 0.20326 | 0.00160 |
| 149 | 1.05 | 0.17241 | 0.17554 | 0.00312 |
| 149 | 1.15 | 0.13821 | 0.14316 | 0.00495 |
| 149 | 1.25 | 0.13310 | 0.13881 | 0.00571 |
| 182 | 1.00 | 0.25790 | 0.24942 | -0.00848 |
| 182 | 1.05 | 0.23361 | 0.22488 | -0.00873 |
| 182 | 1.15 | 0.19080 | 0.18251 | -0.00829 |
| 182 | 1.25 | 0.15610 | 0.14882 | -0.00728 |

## Barrier prices

| Case | Estimator | PCHIP price (SE) | Cubic price (SE) | Cubic - PCHIP (95% CI) |
|---|---|---:|---:|---:|
| case1 | simple | 61.4027 (0.4601) | 61.1195 (0.4591) | -0.2832 [-0.5007, -0.0656] |
| case1 | antithetic | 61.9341 (0.2963) | 61.6396 (0.2957) | -0.2945 [-0.4485, -0.1405] |
| case1 | control_variate | 61.4035 (0.4553) | 61.1024 (0.4544) | -0.3011 [-0.5186, -0.0836] |
| case2 | simple | 194.8247 (1.0205) | 195.0751 (1.0217) | 0.2504 [0.0040, 0.4968] |
| case2 | antithetic | 194.9678 (0.5736) | 195.1669 (0.5740) | 0.1990 [0.0097, 0.3884] |
| case2 | control_variate | 194.8332 (0.7489) | 194.8945 (0.7498) | 0.0614 [-0.1843, 0.3070] |
| case3 | simple | 208.7664 (1.0540) | 208.5870 (1.0540) | -0.1794 [-0.5057, 0.1469] |
| case3 | antithetic | 208.9166 (0.5811) | 208.8858 (0.5818) | -0.0308 [-0.2519, 0.1903] |
| case3 | control_variate | 208.4722 (0.7318) | 207.7719 (0.7385) | -0.7003 [-1.0367, -0.3638] |

## Conclusion

At 125% of spot, cubic spline changes local volatility by +0.151 at 30 days and -0.007 at 182 days. The same expiry smiles therefore lead to different local-vol dynamics between tenors.
On these provisional quotes, cubic spline has 1 non-positive or non-finite local-variance grid cell(s). Its pricing interface raises at such points; inspect or repair the spline before using it for unrestricted paths.
The six-month smile has only sparse near-ATM quotes. Upper-wing local vol, especially near the 125% barrier, depends on the documented last-tenor shape extension.
The largest supplied barrier-price difference is -0.7003 for case3/control_variate (cubic minus PCHIP).
Price-difference confidence intervals require the paired payoff standard error from the shared simulation shocks.
