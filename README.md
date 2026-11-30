# FINA4150 Project 4

Group project code and data for pricing SPX up-and-out European calls with
Monte Carlo simulation.

## Team workflow

- Keep `main` runnable and use one branch per task, for example
  `data/market-inputs`, `surface/spline-comparison`, and `mc/barrier-pricing`.
- Open a pull request to merge each finished task into `main`; ask another
teammate to review it and confirm the shared interface still works.
- Keep reusable calculations in `.py` files. Use notebooks for exploration,
plots, and presentation of results.
- Do not commit virtual environments, caches, or generated temporary files.

## Current volatility-surface code

The current quote file is `spx_vol_surface_inputs_2026-11-18.csv`. The surface
builder in `vol_surface.py` supports PCHIP and cubic-spline maturity
interpolation with the same `sigma_loc(t, S)` interface. Run
`compare_surfaces.py` to produce the provisional comparison, and see
`README_vol_surface.md` for the API, checks, and data assumptions. Rerun the
comparison with the updated quote file when it arrives.

## Setup and run

```bash
python -m pip install -r requirements.txt
python vol_surface.py
python compare_surfaces.py
```

The scripts write diagnostics and plots into `vol_surface_outputs/` and
`vol_surface_comparison/`. Generated
outputs can be reviewed locally; add selected final tables and figures to the
repository when the group agrees they are ready to share.

## Project files

- `Project4.pdf`: assignment specification.
- `spx_vol_surface_inputs_2026-11-18.csv`: current extracted option quotes.
- `vol_surface.py`: current smile fitting and local-volatility implementation.
- `README_vol_surface.md`: surface methodology, API, and current limitations.

