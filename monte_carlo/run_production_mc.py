#!/usr/bin/env python3
"""Official 18-cell run. Thin wrapper around mc_engine.

    python3 monte_carlo/run_production_mc.py
    python3 monte_carlo/run_production_mc.py --n-paths 4000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mc_engine as mc

ROOT = Path(__file__).resolve().parent
CORE_METHODS = {"plain", "antithetic", "control_vanilla"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Official 18-cell UOC Monte Carlo")
    parser.add_argument("--n-paths", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=mc.SEED)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    mkt = mc.load_market()
    print(
        f"S0={mkt.s0:.2f}  K={mkt.k:.2f}  sigma_IV={mkt.sigma_iv:.4%}  "
        f"local=SSVI  N={args.n_paths}  seed={args.seed}"
    )
    rows = mc.run_matrix(args.n_paths, args.seed, mkt, control_type="both")
    core = [r for r in rows if r["method"] in CORE_METHODS]
    extra = [r for r in rows if r["method"] == "control_rr_broadie"]

    print(mc.format_table(core))
    csv_path = args.out_dir / "matrix_18cell.csv"
    mc.write_csv(csv_path, core)
    print(f"wrote {csv_path}")
    print(mc.format_table(extra))
    extra_path = args.out_dir / "extras_rr_broadie.csv"
    mc.write_csv(extra_path, extra)
    print(f"wrote {extra_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
