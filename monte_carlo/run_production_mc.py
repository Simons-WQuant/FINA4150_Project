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


def main() -> int:
    parser = argparse.ArgumentParser(description="Official 18-cell UOC Monte Carlo")
    parser.add_argument("--n-paths", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=mc.SEED)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    csv_path = args.out_dir / "matrix_18cell.csv"
    return mc.main(["--n-paths", str(args.n_paths), "--seed", str(args.seed), "--csv", str(csv_path)])


if __name__ == "__main__":
    raise SystemExit(main())
