# Monte Carlo stage slides

Beamer deck for the MC stage of FINA4150 Project 4. Custom 16:9 theme, XeLaTeX, Helvetica Neue.

```bash
python3 present/generate_figures.py
latexmk -xelatex -interaction=nonstopmode -cd present/mc_stage.tex
```

Figures read `monte_carlo/results/matrix_18cell.csv`.

Output: `present/mc_stage.pdf` (14 slides).

Talk flow:

1. Overview — contract, three cases, barrier figure
2. Engine — `price_barrier` I/O, pipeline logic, GBM vs local-vol log-step, 3×2×3 matrix
3. Variance reduction — antithetic and control variates (L05)
4. Results — constant IV vs cubic local vol, knock-out rates
5. Interpretation — skew, Case 1–3 ranking, VR effectiveness

Official prices use $N=100{,}000$ paths and seed $4150$ (weekly $4151$).
Figures: `barriers.png`, `localvol.png`, `prices.png`, `ko_rates.png`, `efficiency.png`.
Regenerate with `python3 monte_carlo/run_production_mc.py`, then `python3 present/generate_figures.py`.
