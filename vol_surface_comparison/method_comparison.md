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
| case1 | simple | pending teammate Monte Carlo | pending teammate Monte Carlo | pending teammate Monte Carlo |
| case1 | antithetic | pending teammate Monte Carlo | pending teammate Monte Carlo | pending teammate Monte Carlo |
| case1 | control_variate | pending teammate Monte Carlo | pending teammate Monte Carlo | pending teammate Monte Carlo |
| case2 | simple | pending teammate Monte Carlo | pending teammate Monte Carlo | pending teammate Monte Carlo |
| case2 | antithetic | pending teammate Monte Carlo | pending teammate Monte Carlo | pending teammate Monte Carlo |
| case2 | control_variate | pending teammate Monte Carlo | pending teammate Monte Carlo | pending teammate Monte Carlo |
| case3 | simple | pending teammate Monte Carlo | pending teammate Monte Carlo | pending teammate Monte Carlo |
| case3 | antithetic | pending teammate Monte Carlo | pending teammate Monte Carlo | pending teammate Monte Carlo |
| case3 | control_variate | pending teammate Monte Carlo | pending teammate Monte Carlo | pending teammate Monte Carlo |

## Conclusion

At 125% of spot, cubic spline changes local volatility by +0.151 at 30 days and -0.007 at 182 days. The same expiry smiles therefore lead to different local-vol dynamics between tenors.
On these provisional quotes, cubic spline has 1 non-positive or non-finite local-variance grid cell(s). Its pricing interface raises at such points; inspect or repair the spline before using it for unrestricted paths.
The six-month smile has only sparse near-ATM quotes. Upper-wing local vol, especially near the 125% barrier, depends on the documented last-tenor shape extension.
Barrier price differences and Monte Carlo uncertainty remain pending. Fill `barrier_price_results_template_6b6d10b4.csv` and rerun with `--prices`.
