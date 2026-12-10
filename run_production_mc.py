#!/usr/bin/env python3
"""Official 18-cell Monte Carlo grid for FINA4150 Project 4.

Frozen seed, N >= 1e5. Engine matches monte_carlo_demo.ipynb:
exact log-Euler paths, cubic-spline Dupire local vol (implied-vol fallback
on the illegal cell), vanilla Black-Scholes control inside the 18-cell
matrix. PCHIP and GBM barrier CV sit outside the 18 and are written as extras.

Usage:
    python3 run_production_mc.py              # N=100000, seed=4150
    python3 run_production_mc.py --n-paths 4000   # match the teaching notebook
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

from vol_surface import DEFAULT_INPUT, build_surface

ROOT = Path(__file__).resolve().parent
OUT_DEFAULT = ROOT / "mc_results"

N_DAILY = 126
N_WEEKLY = 26
T = 0.5
HALF = 0.5 * T
SEED_DEFAULT = 4150
N_PATHS_DEFAULT = 100_000


def log_msg(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def make_const_vol(sigma: float):
    sig = float(sigma)

    def vol_func(spots, t):
        return np.full(np.shape(spots), sig, dtype=float)

    return vol_func


def local_sigma_raw(t: float, spots: np.ndarray, surf, min_sigma: float = 1e-4) -> np.ndarray:
    spots = np.asarray(spots, dtype=float)
    t_use = min(max(float(t), 1e-9), float(surf.max_maturity))
    forward = np.asarray(surf.forward(t_use), dtype=float)
    y = np.log(np.maximum(spots, 1e-12) / forward)
    variance = np.asarray(surf.local_variance(t_use, y), dtype=float)
    implied = np.asarray(surf.implied_vol(t_use, y), dtype=float)
    good = np.isfinite(variance) & (variance > 0)
    variance = np.where(good, variance, np.maximum(implied, min_sigma) ** 2)
    return np.sqrt(np.maximum(variance, min_sigma ** 2))


def make_local_vol(surf):
    def vol_func(spots, t):
        return local_sigma_raw(t, spots, surf=surf)

    return vol_func


def n_steps_for(case: int) -> int:
    return N_WEEKLY if case == 3 else N_DAILY


def simulate_paths(vol_func, n_steps: int, z: np.ndarray, s0: float, r: float, q: float,
                   scheme: str = "exact") -> tuple[np.ndarray, np.ndarray]:
    dt = T / n_steps
    times = np.linspace(0.0, T, n_steps + 1)
    spots = np.empty((z.shape[0], n_steps + 1), dtype=float)
    spots[:, 0] = s0
    sqrt_dt = sqrt(dt)
    for i in range(n_steps):
        sig = np.asarray(vol_func(spots[:, i], times[i]), dtype=float)
        if scheme == "exact":
            drift = (r - q - 0.5 * sig ** 2) * dt
            spots[:, i + 1] = spots[:, i] * np.exp(drift + sig * sqrt_dt * z[:, i])
        elif scheme == "euler":
            s = spots[:, i]
            spots[:, i + 1] = np.maximum(
                s + (r - q) * s * dt + sig * s * sqrt_dt * z[:, i],
                1e-12,
            )
        else:
            raise ValueError(f"unknown scheme {scheme!r}")
    return times, spots


def barrier_levels(times: np.ndarray, case: int, barrier_low: float, barrier_high: float) -> np.ndarray:
    times = np.asarray(times, dtype=float)
    if case == 1:
        levels = np.full(times.shape, np.inf)
        levels[times >= HALF] = barrier_low
        return levels
    if case == 2:
        return np.where(times < HALF, barrier_low, barrier_high)
    if case == 3:
        return barrier_low + (barrier_high - barrier_low) * (times / T)
    raise ValueError(f"unknown case {case}")


def is_knocked_out(spots: np.ndarray, times: np.ndarray, case: int,
                   barrier_low: float, barrier_high: float) -> np.ndarray:
    levels = barrier_levels(times, case, barrier_low, barrier_high)
    return np.any(spots >= levels[None, :], axis=1)


def barrier_payoffs(spots: np.ndarray, times: np.ndarray, case: int,
                    r: float, k: float, barrier_low: float, barrier_high: float) -> np.ndarray:
    alive = ~is_knocked_out(spots, times, case, barrier_low, barrier_high)
    return exp(-r * T) * np.maximum(spots[:, -1] - k, 0.0) * alive


def vanilla_payoffs(spots: np.ndarray, r: float, k: float) -> np.ndarray:
    return exp(-r * T) * np.maximum(spots[:, -1] - k, 0.0)


def constant_uo_payoffs(spots: np.ndarray, barrier: float, r: float, k: float) -> np.ndarray:
    alive = np.max(spots, axis=1) < barrier
    return exp(-r * T) * np.maximum(spots[:, -1] - k, 0.0) * alive


def mc_stats(samples: np.ndarray) -> tuple[float, float, float]:
    samples = np.asarray(samples, dtype=float)
    mean = float(samples.mean())
    var = float(samples.var(ddof=1))
    se = sqrt(var / samples.size)
    return mean, se, var


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def black_scholes_call(spot, strike, maturity, rate, dividend, sigma) -> float:
    if maturity <= 0 or sigma <= 0:
        return max(spot * exp(-dividend * maturity) - strike * exp(-rate * maturity), 0.0)
    forward = spot * exp((rate - dividend) * maturity)
    vol_sqrt_t = sigma * sqrt(maturity)
    d1 = (log(forward / strike) + 0.5 * vol_sqrt_t ** 2) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return exp(-rate * maturity) * (forward * norm_cdf(d1) - strike * norm_cdf(d2))


def rr_uo_call(spot, strike, barrier, maturity, rate, dividend, sigma) -> float:
    if barrier <= spot or strike >= barrier or sigma <= 0 or maturity <= 0:
        return 0.0
    sv = sigma * sqrt(maturity)
    mu = (rate - dividend) - 0.5 * sigma ** 2
    lam = 1.0 + mu / (sigma ** 2)
    x = log(spot / strike) / sv + lam * sv
    x1 = log(spot / barrier) / sv + lam * sv
    y = log(barrier ** 2 / (spot * strike)) / sv + lam * sv
    y1 = log(barrier / spot) / sv + lam * sv
    df_q = exp(-dividend * maturity)
    df_r = exp(-rate * maturity)
    hs = barrier / spot
    phi, eta = 1.0, -1.0
    b1 = phi * spot * df_q * norm_cdf(phi * x) - phi * strike * df_r * norm_cdf(phi * x - phi * sv)
    b2 = phi * spot * df_q * norm_cdf(phi * x1) - phi * strike * df_r * norm_cdf(phi * x1 - phi * sv)
    hs2l = hs ** (2.0 * lam)
    hs2l2 = hs ** (2.0 * lam - 2.0)
    b3 = (phi * spot * df_q * hs2l * norm_cdf(eta * y)
          - phi * strike * df_r * hs2l2 * norm_cdf(eta * y - eta * sv))
    b4 = (phi * spot * df_q * hs2l * norm_cdf(eta * y1)
          - phi * strike * df_r * hs2l2 * norm_cdf(eta * y1 - eta * sv))
    return b1 - b2 + b3 - b4


def broadie_up_barrier(barrier: float, sigma: float, dt: float) -> float:
    return barrier * exp(0.5 * sigma * sqrt(dt))


def pack_estimator(samples: np.ndarray, n_paths: int, work: int, method: str,
                   case: int, vol_model: str, knock_out: float, e_y_alive: float,
                   beta=None, rho=None, v_star=None, eta_override=None) -> dict:
    price, se, var_cycle = mc_stats(samples)
    n_eff = int(samples.size)
    eta = float(work / n_eff) if eta_override is None else float(eta_override)
    return {
        "case": case,
        "vol_model": vol_model,
        "method": method,
        "price": price,
        "se": se,
        "ci95_low": price - 1.96 * se,
        "ci95_high": price + 1.96 * se,
        "n_effective": n_eff,
        "n_paths": n_paths,
        "work": work,
        "eta": eta,
        "beta": None if beta is None else float(beta),
        "rho": None if rho is None else float(rho),
        "v_star": None if v_star is None else float(v_star),
        "knock_out": float(knock_out),
        "e_y_alive": float(e_y_alive),
        "variance": var_cycle,
        "n_steps": n_steps_for(case),
        "monitoring": "weekly" if case == 3 else "daily",
        "samples": np.asarray(samples, dtype=float),
    }


def apply_control(y: np.ndarray, ctrl: np.ndarray, v_star: float) -> tuple[np.ndarray, float, float]:
    cov = np.cov(y, ctrl, ddof=1)
    var_c = float(cov[1, 1])
    beta = float(cov[0, 1] / var_c) if var_c > 0 else 0.0
    rho = float(np.corrcoef(y, ctrl)[0, 1])
    samples = y + beta * (v_star - ctrl)
    return samples, beta, rho


def estimators_from_paths(case: int, vol_model: str, spots_plus: np.ndarray, spots_minus: np.ndarray,
                          times: np.ndarray, market: dict, bs_vanilla: float,
                          barrier_v_star: float | None) -> dict[str, dict]:
    r, k = market["r"], market["k"]
    blow, bhigh = market["barrier_low"], market["barrier_high"]
    n_paths = spots_plus.shape[0]
    y_p = barrier_payoffs(spots_plus, times, case, r, k, blow, bhigh)
    y_m = barrier_payoffs(spots_minus, times, case, r, k, blow, bhigh)
    v_p = vanilla_payoffs(spots_plus, r, k)
    v_m = vanilla_payoffs(spots_minus, r, k)
    ko = is_knocked_out(spots_plus, times, case, blow, bhigh)
    ko_rate = float(ko.mean())
    alive = ~ko
    e_y_alive = float(y_p[alive].mean()) if np.any(alive) else float("nan")

    pair_y = 0.5 * (y_p + y_m)
    pair_v = 0.5 * (v_p + v_m)

    plain = pack_estimator(y_p, n_paths, n_paths, "plain", case, vol_model, ko_rate, e_y_alive)
    anti = pack_estimator(pair_y, n_paths, 2 * n_paths, "antithetic", case, vol_model, ko_rate, e_y_alive)
    cv_samples, beta, rho = apply_control(y_p, v_p, bs_vanilla)
    cv = pack_estimator(cv_samples, n_paths, n_paths, "control_vanilla", case, vol_model,
                        ko_rate, e_y_alive, beta=beta, rho=rho, v_star=bs_vanilla)

    out = {"plain": plain, "antithetic": anti, "control_vanilla": cv}

    if barrier_v_star is not None:
        b_p = constant_uo_payoffs(spots_plus, blow, r, k)
        b_samples, b_beta, b_rho = apply_control(y_p, b_p, barrier_v_star)
        out["control_barrier"] = pack_estimator(
            b_samples, n_paths, n_paths, "control_barrier", case, vol_model,
            ko_rate, e_y_alive, beta=b_beta, rho=b_rho, v_star=barrier_v_star,
        )
    return out


def attach_y(group: dict[str, dict]) -> None:
    plain_var = group["plain"]["variance"]
    for row in group.values():
        row["y_accel"] = row["eta"] * row["variance"] / plain_var if plain_var > 0 else float("nan")


def row_public(row: dict) -> dict:
    skip = {"samples"}
    return {k: v for k, v in row.items() if k not in skip}


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {}
            for key in fields:
                value = row.get(key, "")
                if value is None:
                    out[key] = ""
                elif isinstance(value, float):
                    out[key] = f"{value:.10g}"
                else:
                    out[key] = value
            writer.writerow(out)


def fmt_num(value, digits=3, none="---"):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return none
    return f"{value:.{digits}f}"


def print_table(rows: list[dict], title: str) -> None:
    print(title)
    header = (f"{'case':>4} {'vol':<10} {'method':<18} {'price':>10} {'SE':>8} "
              f"{'CI low':>9} {'CI high':>9} {'KO':>7} {'y':>7} {'rho':>7} {'beta':>7}")
    print(header)
    print("-" * len(header))
    for r in sorted(rows, key=lambda x: (x["case"], x["vol_model"], x["method"])):
        print(f"{r['case']:4d} {r['vol_model']:<10} {r['method']:<18} "
              f"{r['price']:10.4f} {r['se']:8.4f} {r['ci95_low']:9.2f} {r['ci95_high']:9.2f} "
              f"{r['knock_out']:7.2%} {r['y_accel']:7.3f} "
              f"{fmt_num(r['rho'], 3):>7} {fmt_num(r['beta'], 3):>7}")
    print()


def markdown_18(rows: list[dict], n_paths: int, seed: int) -> str:
    lines = [
        "# Official 18-cell Monte Carlo grid",
        "",
        f"- N = {n_paths:,} paths, seed `{seed}` (daily) / `{seed + 1}` (weekly).",
        "- Local vol = cubic-spline Dupire, with implied-vol fallback on the illegal cell.",
        "- Control inside this grid: Black-Scholes European call on the same path.",
        "- Shared Z within each case; constant vol and local vol use the same shocks.",
        "",
        "| Case | Vol | Method | Price | SE | 95% CI | KO | y | rho | beta_cv | E[Y given alive] |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    order = ["plain", "antithetic", "control_vanilla"]
    for case in (1, 2, 3):
        for vol in ("constant", "local"):
            for method in order:
                r = next(x for x in rows if x["case"] == case and x["vol_model"] == vol
                         and x["method"] == method)
                ci = f"[{r['ci95_low']:.2f}, {r['ci95_high']:.2f}]"
                rho = fmt_num(r["rho"], 3)
                beta = fmt_num(r["beta"], 3)
                lines.append(
                    f"| {case} | {vol} | {method} | {r['price']:.4f} | {r['se']:.4f} | {ci} | "
                    f"{100 * r['knock_out']:.2f}% | {r['y_accel']:.3f} | {rho} | {beta} | "
                    f"{r['e_y_alive']:.2f} |"
                )
    return "\n".join(lines) + "\n"


def run(n_paths: int, seed: int, out_dir: Path) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_msg(f"building surfaces; N={n_paths:,} seed={seed}")
    surface = build_surface(method="cubic_spline")
    surface_pchip = build_surface(method="pchip")
    s0 = float(surface.spot)
    r = float(surface.rate)
    q = float(surface.dividend)
    k = 1.05 * s0
    barrier_low = 1.15 * s0
    barrier_high = 1.25 * s0
    y_strike = log(k / float(surface.forward(T)))
    sigma_const = float(surface.implied_vol(T, y_strike))
    market = {"s0": s0, "r": r, "q": q, "k": k,
              "barrier_low": barrier_low, "barrier_high": barrier_high,
              "sigma_const": sigma_const}
    bs_vanilla = black_scholes_call(s0, k, T, r, q, sigma_const)
    dt_daily = T / N_DAILY
    dt_weekly = T / N_WEEKLY
    barrier_v_star_daily = rr_uo_call(
        s0, k, broadie_up_barrier(barrier_low, sigma_const, dt_daily), T, r, q, sigma_const,
    )
    barrier_v_star_weekly = rr_uo_call(
        s0, k, broadie_up_barrier(barrier_low, sigma_const, dt_weekly), T, r, q, sigma_const,
    )
    input_sha256 = hashlib.sha256(Path(DEFAULT_INPUT).read_bytes()).hexdigest()
    log_msg(f"S0={s0:.2f} K={k:.2f} sigma_IV={sigma_const:.6f} BS={bs_vanilla:.4f}")
    log_msg(f"input sha256={input_sha256[:16]}...")

    rng = np.random.default_rng(seed)
    z_daily = rng.standard_normal((n_paths, N_DAILY))
    z_weekly = np.random.default_rng(seed + 1).standard_normal((n_paths, N_WEEKLY))

    vol_specs = [
        ("constant", make_const_vol(sigma_const), True),
        ("local", make_local_vol(surface), False),
        ("pchip", make_local_vol(surface_pchip), False),
    ]

    path_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for vol_name, vol_func, _ in vol_specs:
        for grid, z in (("daily", z_daily), ("weekly", z_weekly)):
            log_msg(f"simulate {vol_name} {grid} +Z")
            times, spots_p = simulate_paths(vol_func, z.shape[1], z, s0, r, q)
            log_msg(f"simulate {vol_name} {grid} -Z")
            _, spots_m = simulate_paths(vol_func, z.shape[1], -z, s0, r, q)
            path_cache[(vol_name, grid)] = (times, spots_p, spots_m)

    core: list[dict] = []
    extras: list[dict] = []
    pchip_by_key: dict[tuple[int, str], dict] = {}
    cubic_by_key: dict[tuple[int, str], dict] = {}

    for case in (1, 2, 3):
        grid = "weekly" if case == 3 else "daily"
        bstar = barrier_v_star_weekly if case == 3 else barrier_v_star_daily
        for vol_name, _, want_barrier_cv in vol_specs:
            times, spots_p, spots_m = path_cache[(vol_name, grid)]
            group = estimators_from_paths(
                case, vol_name, spots_p, spots_m, times, market, bs_vanilla,
                bstar if want_barrier_cv else None,
            )
            attach_y(group)
            if vol_name in ("constant", "local"):
                for method in ("plain", "antithetic", "control_vanilla"):
                    core.append(group[method])
                if "control_barrier" in group:
                    extras.append(group["control_barrier"])
            if vol_name == "local":
                for method, row in group.items():
                    cubic_by_key[(case, method)] = row
            if vol_name == "pchip":
                for method, row in group.items():
                    pchip_by_key[(case, method)] = row

    paired = []
    for case in (1, 2, 3):
        for method in ("plain", "antithetic", "control_vanilla"):
            cubic = cubic_by_key[(case, method)]
            pchip = pchip_by_key[(case, method)]
            diff = cubic["samples"] - pchip["samples"]
            d_mean, d_se, _ = mc_stats(diff)
            paired.append({
                "case": case,
                "method": method,
                "estimator": {"plain": "simple", "antithetic": "antithetic",
                              "control_vanilla": "control_variate"}[method],
                "cubic_price": cubic["price"],
                "cubic_se": cubic["se"],
                "pchip_price": pchip["price"],
                "pchip_se": pchip["se"],
                "diff": d_mean,
                "paired_se": d_se,
                "ci95_low": d_mean - 1.96 * d_se,
                "ci95_high": d_mean + 1.96 * d_se,
                "n_paths": n_paths,
                "seed": seed,
                "time_steps": n_steps_for(case),
                "monitoring": "weekly" if case == 3 else "daily",
            })

    for row in core + extras:
        row["seed"] = seed
        row["n_paths"] = n_paths

    print()
    print_table(core, f"Core 3 x 2 x 3 matrix  |  N={n_paths:,}  seed={seed}  local=cubic")
    print_table(extras, "Extra: constant-vol barrier CV (RR + Broadie)")
    print("Paired cubic minus PCHIP (identical Z)")
    print(f"{'case':>4} {'method':<18} {'cubic':>10} {'pchip':>10} {'diff':>10} {'paired SE':>10} {'95% CI':>22}")
    print("-" * 90)
    for p in paired:
        print(f"{p['case']:4d} {p['method']:<18} {p['cubic_price']:10.4f} {p['pchip_price']:10.4f} "
              f"{p['diff']:10.4f} {p['paired_se']:10.4f} "
              f"[{p['ci95_low']:8.2f}, {p['ci95_high']:8.2f}]")
    print()

    public_core = [row_public(r) for r in core]
    public_extras = [row_public(r) for r in extras]
    fields = [
        "case", "vol_model", "method", "n_paths", "seed", "n_steps", "monitoring",
        "price", "se", "ci95_low", "ci95_high", "knock_out", "y_accel", "rho", "beta",
        "eta", "variance", "e_y_alive", "v_star", "work", "n_effective",
    ]
    write_csv(out_dir / "matrix_18cell.csv", public_core, fields)
    write_csv(out_dir / "extras_barrier_cv.csv", public_extras, fields)
    write_csv(out_dir / "paired_cubic_minus_pchip.csv", paired, [
        "case", "method", "estimator", "cubic_price", "cubic_se", "pchip_price", "pchip_se",
        "diff", "paired_se", "ci95_low", "ci95_high", "n_paths", "seed", "time_steps", "monitoring",
    ])

    price_rows = []
    for p in paired:
        price_rows.append({
            "input_sha256": input_sha256,
            "case": f"case{p['case']}",
            "estimator": p["estimator"],
            "pchip_price": f"{p['pchip_price']:.10g}",
            "pchip_se": f"{p['pchip_se']:.10g}",
            "cubic_spline_price": f"{p['cubic_price']:.10g}",
            "cubic_spline_se": f"{p['cubic_se']:.10g}",
            "paired_difference_se": f"{p['paired_se']:.10g}",
            "n_paths": n_paths,
            "seed": seed,
            "time_steps": p["time_steps"],
            "monitoring": p["monitoring"],
        })
    template_fields = [
        "input_sha256", "case", "estimator", "pchip_price", "pchip_se",
        "cubic_spline_price", "cubic_spline_se", "paired_difference_se",
        "n_paths", "seed", "time_steps", "monitoring",
    ]
    filled = ROOT / "vol_surface_comparison" / f"barrier_price_results_{input_sha256[:8]}.csv"
    write_csv(filled, price_rows, template_fields)
    write_csv(out_dir / f"barrier_price_results_{input_sha256[:8]}.csv", price_rows, template_fields)

    meta = {
        "n_paths": n_paths,
        "seed": seed,
        "seed_weekly": seed + 1,
        "n_daily": N_DAILY,
        "n_weekly": N_WEEKLY,
        "T": T,
        "S0": s0,
        "K": k,
        "B115": barrier_low,
        "B125": barrier_high,
        "r": r,
        "q": q,
        "sigma_const": sigma_const,
        "bs_vanilla": bs_vanilla,
        "barrier_v_star_daily": barrier_v_star_daily,
        "barrier_v_star_weekly": barrier_v_star_weekly,
        "input_sha256": input_sha256,
        "scheme": "exact",
        "primary_local_vol": "cubic_spline",
        "elapsed_sec": time.perf_counter() - t0,
        "matrix": public_core,
        "extras_barrier_cv": public_extras,
        "paired_cubic_minus_pchip": paired,
    }
    (out_dir / "production_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "matrix_18cell.md").write_text(markdown_18(public_core, n_paths, seed), encoding="utf-8")
    log_msg(f"wrote {out_dir} in {meta['elapsed_sec']:.1f}s")
    log_msg(f"filled price CSV {filled}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-paths", type=int, default=N_PATHS_DEFAULT)
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    if args.n_paths < 2:
        raise SystemExit("n-paths must be at least 2")
    run(args.n_paths, args.seed, args.out_dir)


if __name__ == "__main__":
    main()
