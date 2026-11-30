# FINA4150 Project 4

Group project code and data for pricing SPX up-and-out European calls with Monte Carlo simulation.

## Volatility surface work

The repository contains the current extracted quotes, the smile and local-volatility implementation, and a comparison of PCHIP and cubic-spline maturity interpolation.

- `vol_surface.py`: fits the smiles and exposes `sigma_loc(t, S)` for Monte Carlo.
- `compare_surfaces.py`: runs both interpolation methods and writes comparison diagnostics.
- `README_vol_surface.md`: model assumptions, API, checks, and limitations.
- `vol_surface_comparison/method_comparison.md`: current provisional comparison and Monte Carlo handoff.
- `spx_vol_surface_inputs_2026-11-18.csv`: quote input used for the current run.

The assignment PDF is not included in this GitHub repository. Keep using the copy distributed to the group.

## Setup and run

```bash
python -m pip install -r requirements.txt
python vol_surface.py
python compare_surfaces.py
```

The scripts regenerate the diagnostic tables and plots under `vol_surface_outputs/` and `vol_surface_comparison/`. The current cubic-spline surface has an invalid local-variance grid cell noted in the comparison report; review that limitation before using it for Monte Carlo.

When revised quotes arrive, rerun the comparison with:

```bash
python compare_surfaces.py --input PATH_TO_QUOTES.csv --data-label updated_quotes
```

## Team workflow

- Keep `main` runnable; use a branch per task and open a pull request for review.
- Keep reusable calculations in Python files. Avoid committing virtual environments, caches, and temporary files.
- Coordinate Monte Carlo inputs and random seeds with the surface implementation before comparing prices.
