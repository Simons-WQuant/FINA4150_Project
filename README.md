# FINA4150 Project 4

SPX up-and-out European call: Dupire local vol plus Monte Carlo.

```
surface/         volatility surface (quotes, Dupire, PCHIP vs cubic)
monte_carlo/     MC engine, demo notebook, official 18-cell results
present/         Beamer slides for the MC stage
```

## Setup

```bash
python -m pip install -r requirements.txt
```

## Surface

```bash
python surface/vol_surface.py --method cubic_spline --output-dir surface/comparison/cubic_spline
python surface/compare_surfaces.py
python surface/generate_3d_surface.py
```

Details: `surface/README.md`. Quote file: `surface/data/spx_vol_surface_inputs_2026-11-18.csv`.

## Monte Carlo

```bash
python monte_carlo/mc_engine.py --n-paths 4000
python monte_carlo/run_production_mc.py
```

- Engine: `monte_carlo/mc_engine.py`
- Walkthrough: `monte_carlo/monte_carlo_demo.ipynb` (open that folder, $N=4000$)
- Official grid: `monte_carlo/results/matrix_18cell.csv` ($N=10^5$, seed $4150$)

## Slides

```bash
python present/generate_figures.py
latexmk -xelatex -interaction=nonstopmode -cd present/mc_stage.tex
```

## Team workflow

Keep `main` runnable. Use a branch per task. Do not commit virtualenvs, caches, or LaTeX intermediates.
