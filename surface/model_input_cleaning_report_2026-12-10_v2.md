# SPX v2 model-input cleaning report

## Delivered input and status

`Input/spx_model_input_2026-12-10_v2.csv` contains **4,202** selected
midpoint/IV quotes at **13 expiries (8–189 days)**. It is a reproducible,
liquid OTM **calibration input**. It is **not yet an approved local-volatility
input for barrier Monte Carlo**: both interpolation methods still fail the
positive-local-variance check. The exact row-level filters are implemented in
`prepare_refreshed_quotes.py` and `prepare_model_input.py`; their JSON reports
record source hashes, counts, tenor coverage, and the retained CSV hash.

The source is `Input/new_spx_data_2026-12-10_v2.csv` (15,334 rows). It uses
one spot, `S0=7046.57`, and constant `r=3.91%`, `q=1.1742%`. Rows beyond
189 days were excluded because this project prices a six-month option.

## Errors found and cleaning waterfall

| Step / reason | Rows removed | Rows remaining |
|---|---:|---:|
| Raw v2 source | — | 15,334 |
| Beyond 189-day project horizon | 4,336 | 10,998 |
| Non-finite or non-positive IV/price fields | 607 | 10,391 |
| Strike outside `0.65 <= K/S0 <= 1.35` | 550 | 9,841 |
| In-the-money side of a put/call pair | 4,721 | 5,120 |
| Missing, zero or invalid bid/ask | 9 | 5,111 |
| Relative spread `(Ask-Bid)/MidPrice > 25%` | 636 | 4,475 |
| Duplicate expiry/strike: less liquid observation | 273 | **4,202** |

The first two checks also enforce a valid option type, positive maturity and
strike, a midpoint inside the bid/ask interval, European Black–Scholes price
bounds, and consistency between the team's IV and midpoint. No additional
rows failed these checks. For each strike, the second layer keeps an OTM put
when `K<F_T` or an OTM call when `K>=F_T`. Duplicate SPX/SPXW observations
are resolved by narrowest relative spread, then absolute spread and ticker.
No IV or option midpoint is replaced or averaged in the final CSV.

The original v2 `Forward` is incorrect: it exceeds
`S0*exp((r-q)*T)` by **248.2% at 8 days**, falling to **3.94% at 189 days**.
Its `LogMoneyness` therefore also uses the wrong forward. Both fields are
recomputed using the stated fixed carry; `RawForward` and
`RawLogMoneyness` remain in the delivered CSV. `RelativeSpread` and
`CalibrationSide` explain each retained quote.

The GitHub repository carries a compact model-column export with the same
4,202 observations. The full local CSV retains these audit columns.

Finite source IVs reprice their own midpoint under the row's `S0`, `r`, and
`q`, but the two option types are not mutually consistent. In the original
v2 source, the fixed-carry put–call parity value lies outside the quoted
bid/ask interval for **181/181** matched strikes in the 127-day target band
and **78/78** at 189 days (`0.90 <= K/S0 <= 1.25`). Choosing one OTM side
avoids averaging conflicting call/put IVs; it does **not** establish that
the market snapshot is arbitrage-free or identify which quote is correct.

## Coverage and calibration check

The 25% spread rule removes all quotes within one percentage point of the
115% spot strike at 8, 21 and 36 days. It leaves no quotes near 125% spot
through 127 days; 189 days has four such retained quotes. Thus early barrier
wing values are extrapolations and require sensitivity analysis. Raising the
spread limit to 50% retains some more upper-wing quotes, but admits prices
with very wide markets and does not remove the local-variance failures.

On the **retained subset** the tanh-smile IV fit RMSE is **0.00595** (0.595
volatility points). These errors are not directly comparable with the full
v2 quote fit, because the observations differ. Diagnostics on the same
simulation grid are:

| Method | Calendar violations | Strike-convexity violations | Invalid local-variance cells |
|---|---:|---:|---:|
| PCHIP | 0 after calendar projection | 0 | 1,201 (5.41%) |
| Cubic spline | 788 | 17 | 780 (3.51%) |

At a fixed 125% spot, PCHIP local variance is invalid on **71/184** daily
times and cubic spline on **45/184**. At 115% spot the counts are **14/184**
and **11/184**. The plots and full checks are in
`vol_surface_comparison_2026-12-10_v2_clean25/`; the interactive 3D view is
`vol_surface_3d_2026-12-10_v2_clean25.html`.

## Remaining work before pricing

1. Ask the data teammate to align option and index timestamps, confirm the
   SPX/SPXW contract and settlement conventions, and resolve bid/ask parity
   failures under the agreed fixed carry. If spot or carry changes, re-invert
   IVs and rerun this cleaning script.
2. Refit the surface with explicit calendar and strike-convexity constraints,
   and document the 115%–125% upper-wing extrapolation. A zero calendar count
   after projection is not proof that the fitted expiry smiles are consistent.
3. Gate Monte Carlo on positive, finite local variance throughout the path
   domain and monitoring schedule. No barrier price or price uncertainty was
   inferred from the current data.

