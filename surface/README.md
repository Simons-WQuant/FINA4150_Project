# SPX volatility surfaces • 10 December 2026

The current calibration uses 4,202 cleaned quotes across 13 expiries at spot 7046.57, rate 3.91% and dividend yield 1.1742%. The cleaning report documents all filters and the two corrected fields. To reproduce the run from the Project directory:

The GitHub copy of the cleaned CSV keeps the model columns at 11 significant digits. It has the same 4,202 observations and reproduces the SSVI RMSE to nine decimal places. The full local CSV also keeps audit columns for the original forward and moneyness values. The raw v2 source is needed to rerun the cleaning scripts.

    python prepare_model_input.py
    python compare_surfaces.py
    python ssvi_surface.py
    python generate_3d_surface.py

## Results on identical quotes

| Model | IV RMSE (volatility points) | Calendar violations | Convexity violations | Invalid local variance |
|---|---:|---:|---:|---:|
| Tanh + PCHIP | 0.595 | 0 | 0 | 1201 |
| Tanh + cubic spline | 0.595 | 788 | 17 | 780 |
| Constrained SSVI | 1.008 | 0 | 0 | 0 |

The baseline counts use calendar-adjusted tenor nodes. All three models use the same 80 maturity by 281 log-forward-moneyness grid. The fitted SSVI uses a PCHIP curve through strictly increasing ATM total variances, with a zero origin. Its smile uses phi(theta) = eta/sqrt(theta+offset). The global shape parameters minimize squared IV error by coordinate search. This shape has increasing theta*phi and decreasing phi. The fit enforces theta*phi*(1+abs(rho)) < 4 and theta*phi^2*(1+abs(rho)) < 4 over the fitted horizon by checking their maxima at the last tenor. See [Gatheral and Jacquier](https://arxiv.org/abs/1204.0646).

Use the SSVI local volatility for a trial simulation. From the Project directory:

    from ssvi_surface import build_surface
    surface = build_surface()
    sigma = surface.sigma_loc(30/365, 1.15*surface.spot)

Times are ACT/365 from valuation. Valid times extend from zero through 189 days. At day 184 local vols at 105%, 115% and 125% of spot are 16.68%, 12.41% and 13.82%. The checks establish numerical admissibility on the tested grid. Early upper-wing volatility depends on extrapolation and original put-call parity discrepancies remain. Vanilla repricing and wing sensitivity would measure the effect on MC prices.

## Files

- Input/spx_model_input_2026-12-10_v2.csv contains the regenerated quotes.
- ssvi_results/calibration.json and ssvi_results/daily_local_vol.csv contain the SSVI fit and validation.
- vol_surface_comparison_2026-12-10_v2_clean25 contains the refreshed lecture-model baselines.
- vol_surface_3d_current.html shows all three surfaces.
- Archive/pre_clean25 preserves previous data, reports, visualizations and the original preparation script using their original relative paths. A locked November input also remains in Input.

