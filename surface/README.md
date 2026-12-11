# Implied and local volatility surface

`vol_surface.py` builds the group's volatility surface from a quote CSV and
exposes a local-volatility function for the barrier Monte Carlo implementation.
It supports `pchip` and `cubic_spline` maturity interpolation.

## Run

From the repo root, run:

```bash
python surface/vol_surface.py
python surface/vol_surface.py --method cubic_spline --output-dir surface/comparison/cubic_spline
python surface/compare_surfaces.py
```

The scripts use Python's standard library and NumPy. The single-method CLI
writes to `surface/outputs/` by default. The comparison CLI writes
both methods and their comparison to `surface/comparison/` and
labels the current CSV provisional.

Open `surface/vol_surface_3d.html` in a browser for an interactive surface
viewer. Drag to rotate, scroll to zoom, and select either interpolation method
or volatility measure. Regenerate it after replacing the quote file with:

```bash
python surface/generate_3d_surface.py --input UPDATED_QUOTES.csv
```

When the revised data arrives, rerun with its path:

```bash
python surface/compare_surfaces.py --input UPDATED_QUOTES.csv --data-label updated_quotes
```

The comparison runner fits both methods from the same quote file and verifies
that expiry smile parameters and spot/rate/dividend inputs match.

## Monte Carlo interface

```python
import sys
sys.path.append(".")
from vol_surface import build_surface

pchip = build_surface(method="pchip")
cubic = build_surface(method="cubic_spline")
sigma_pchip = pchip.sigma_loc(t=0.25, spot=7323.63)
sigma_cubic = cubic.sigma_loc(t=0.25, spot=7323.63)
```

Pass the revised CSV path as the first argument to `build_surface` after it
arrives. `t` is years from the quote date on an ACT/365 basis and `spot` is the current
index level along the simulated path. The underlying risk-neutral drift keeps
the group's fixed rate (3.9%) and dividend yield (1.1636%) and the forward is
`S0 * exp((r - q) * t)`. `implied_vol(t, y)` and `total_variance(t, y)` accept
log-forward moneyness `y = ln(K/F_t)`; `local_variance(t, y)` returns the
Dupire local variance at that coordinate. The loader checks that the CSV's
rate, dividend, and forwards agree with these assumptions.

## Method and data handling

- Duplicate quotes at the same expiry and strike are consolidated with the
  median total variance. Call/put IV differences are reported when both types
  occur at an identical expiry and strike.
- Wide relative bid/ask spreads are downweighted in the smile fit. Quotes
  missing either bid or ask are retained and receive a conservative fallback
  spread weight.
- Each expiry uses the lecture's tanh variance smile. When the final expiry
  lacks both wings, its ATM variance is anchored to observed quotes and its
  skew, curvature, and wing decay are extrapolated from the prior three tenors.
  A sufficiently broad updated final expiry is fitted independently.
- Both methods connect the fitted smiles by interpolating total variance at
  fixed forward moneyness. They receive the same zero-variance origin and
  calendar-adjusted tenor nodes. `pchip` preserves monotonicity between nodes;
  `cubic_spline` uses a C2 spline with the same origin tangent and a natural
  right boundary. The cubic spline can overshoot between nodes, which the
  comparison report measures.
- Dupire derivatives use each interpolator's time derivative and centered
  finite differences in log-forward moneyness. Non-positive or non-finite
  local variance raises `ValueError` through `sigma_loc(t, S)`.

The reported local-vol and static-arbitrage checks cover maturities through
184 days and log-forward moneyness from -0.35 to 0.25 (approximately 70% to
128% of the forward), including the assignment's 115%-125% barriers. Queries
outside that checked range are extrapolations and are not validated by the
report. The last-tenor extension sensitivity compares the stated shape trend
with carrying forward the 149-day shape.

## Comparison and Monte Carlo prices

`surface/comparison/method_comparison.md` contains the provisional
surface results and a barrier-price table. The comparison folder also has a
`barrier_price_results_template_<quote-hash>.csv` with one row for each barrier case and
estimator. The Monte Carlo teammate should run both surfaces with identical
random shocks, path count, time steps, and monitoring schedule, then fill each
row's prices, standard errors, and shared settings. Report the paired
standard error of the pathwise price difference to obtain a valid 95%
confidence interval for the method comparison. When it is blank, the table
shows the price difference and marks its interval pending.

The template records the input CSV's SHA-256 digest, so prices from older
quotes cannot be joined to an updated surface. After filling the table, run
the command with the actual generated template path:

```powershell
python surface/compare_surfaces.py --input UPDATED_QUOTES.csv --data-label updated_quotes --prices 'PATH_TO_FILLED_TEMPLATE.csv'
```

The current CSV has no Monte Carlo output. Its barrier-price cells remain
pending, and its surface results are marked provisional. The current cubic
spline has one invalid local-variance grid cell near the early upper wing;
unrestricted cubic-spline paths need a repaired surface or revised data.

## Outputs

- `surface_report.json`: input diagnostics, fit errors, calendar projection,
  static-arbitrage checks, local-variance range, and sparse-tenor sensitivity.
- `consolidated_quotes.csv`, `smile_parameters.csv`,
  `sparse_tenor_sensitivity.csv`, and `local_vol_grid.csv`: inspectable data
  behind the fit and local-vol model.
- `surface_smiles.svg`, `implied_vol_surface.svg`, and
  `local_vol_surface.svg`: fitted smiles, implied-volatility surface, and
  local-volatility surface.
- The comparison directory contains those files in separate `pchip/` and
  `cubic_spline/` folders, plus `local_vol_difference.svg`,
  `representative_local_vol.csv`, `method_comparison.csv`,
  `method_comparison.json`, and `method_comparison.md`.

