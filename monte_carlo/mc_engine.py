"""
Monte Carlo engine for an SPX up-and-out European call.

V_0 = E^Q[ e^{-rT} (S_T - K)^+ 1_{tau > T} ]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "surface"))

from ssvi_surface import build_surface as build_ssvi

T = 0.5
HALF = 0.5 * T
N_DAILY = 126
N_WEEKLY = 26
SEED = 4150


@dataclass(frozen=True)
class Market:
    s0: float           #Spot
    r: float            #Risk-free rate
    q: float            #Dividend yield
    k: float            #Strike price
    b115: float         #Barrier 115% of spot
    b125: float         #Barrier 125% of spot
    sigma_iv: float     #Implied vol
    surface: object     #Local vol surface


def load_market() -> Market:
    surface = build_ssvi()
    s0 = float(surface.spot)
    r = float(surface.rate)
    q = float(surface.dividend)
    k = 1.05 * s0
    y = log(k / float(surface.forward(T)))
    return Market(
        s0=s0, r=r, q=q, k=k,
        b115=1.15 * s0, b125=1.25 * s0,
        sigma_iv=float(surface.implied_vol(T, y)),
        surface=surface,
    )


def n_steps(case: int) -> int:
    return N_WEEKLY if case == 3 else N_DAILY


def const_vol(sigma: float):
    sig = float(sigma)

    def vol_func(spots, t):
        return np.full(np.shape(spots), sig, dtype=float)

    return vol_func


def local_vol(surface):
    """SSVI Dupire sigma_loc(t,S). Illegal cells fall back to implied vol."""

    def vol_func(spots, t):
        spots = np.asarray(spots, dtype=float)
        t_use = min(max(float(t), 1e-9), float(surface.max_maturity))
        y = np.log(np.maximum(spots, 1e-12) / surface.forward(t_use))
        var = np.asarray(surface.local_variance(t_use, y), dtype=float)
        iv = np.asarray(surface.implied_vol(t_use, y), dtype=float)
        good = np.isfinite(var) & (var > 0)
        var = np.where(good, var, np.maximum(iv, 1e-4) ** 2)
        return np.sqrt(np.maximum(var, 1e-8))

    return vol_func


def simulate(vol_func, z: np.ndarray, mkt: Market) -> tuple[np.ndarray, np.ndarray]:
    """Exact log-step: S += S * exp((r-q-1/2 sigma^2) dt + sigma sqrt(dt) Z)."""
    n_paths, steps = z.shape
    dt = T / steps
    times = np.linspace(0.0, T, steps + 1)
    spots = np.empty((n_paths, steps + 1))
    spots[:, 0] = mkt.s0
    sqrt_dt = sqrt(dt)
    for i in range(steps):
        sig = np.asarray(vol_func(spots[:, i], times[i]), dtype=float)
        drift = (mkt.r - mkt.q - 0.5 * sig ** 2) * dt
        spots[:, i + 1] = spots[:, i] * np.exp(drift + sig * sqrt_dt * z[:, i])
    return times, spots


def barrier(times: np.ndarray, case: int, mkt: Market) -> np.ndarray:
    t = np.asarray(times, dtype=float)
    if case == 1:
        b = np.full(t.shape, np.inf)
        b[t >= HALF] = mkt.b115
        return b
    if case == 2:
        return np.where(t < HALF, mkt.b115, mkt.b125)
    if case == 3:
        return mkt.b115 + (mkt.b125 - mkt.b115) * (t / T)
    raise ValueError(f"unknown case {case}")


def knocked_out(spots: np.ndarray, times: np.ndarray, case: int, mkt: Market) -> np.ndarray:
    return np.any(spots >= barrier(times, case, mkt)[None, :], axis=1)


def payoff(spots: np.ndarray, times: np.ndarray, case: int, mkt: Market):
    """Y = e^{-rT} (S_T - K)^+ 1_{tau > T}, plus knock-out mask."""
    ko = knocked_out(spots, times, case, mkt)
    y = exp(-mkt.r * T) * np.maximum(spots[:, -1] - mkt.k, 0.0) * (~ko)
    return y, ko


def vanilla_payoff(spots: np.ndarray, mkt: Market) -> np.ndarray:
    return exp(-mkt.r * T) * np.maximum(spots[:, -1] - mkt.k, 0.0)


def rr_barrier(case: int, mkt: Market) -> float:
    """Constant barrier for the RR control: 115% on Case 1, 125% on Cases 2--3."""
    return mkt.b115 if case == 1 else mkt.b125


def broadie_h_sim(h: float, sigma: float, dt: float) -> float:
    """Discrete-grid proxy for a continuous barrier: H_sim = H exp(-1/2 σ √Δt)."""
    return float(h) * exp(-0.5 * float(sigma) * sqrt(float(dt)))


def rr_broadie_payoff(spots: np.ndarray, times: np.ndarray, case: int, mkt: Market) -> np.ndarray:
    """V_a: same path, knock-out vs Broadie-shifted constant barrier."""
    dt = T / max(len(times) - 1, 1)
    h_sim = broadie_h_sim(rr_barrier(case, mkt), mkt.sigma_iv, dt)
    ko = np.any(spots >= h_sim, axis=1)
    return exp(-mkt.r * T) * np.maximum(spots[:, -1] - mkt.k, 0.0) * (~ko)


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def bs_call(mkt: Market) -> float:
    """Black-Scholes call at sigma_IV(T,K). Valid V* under SSVI local vol too."""
    s, k, r, q, sig = mkt.s0, mkt.k, mkt.r, mkt.q, mkt.sigma_iv
    fwd = s * exp((r - q) * T)
    v = sig * sqrt(T)
    d1 = (log(fwd / k) + 0.5 * v * v) / v
    d2 = d1 - v
    return exp(-r * T) * (fwd * _cdf(d1) - k * _cdf(d2))


def rr_uoc_call(mkt: Market, h: float, sigma: float | None = None) -> float:
    """Broadie-Rogers up-and-out call with constant barrier H < K."""
    s, k, r, q = mkt.s0, mkt.k, mkt.r, mkt.q
    sig = mkt.sigma_iv if sigma is None else float(sigma)
    h = float(h)
    if k >= h:
        raise ValueError("RR UOC has to satisfy K < H")
    if sig <= 0.0 or T <= 0.0:
        return 0.0
    b = r - q
    mu = (b - 0.5 * sig * sig) / (sig * sig)
    vol = sig * sqrt(T)
    ebr = exp((b - r) * T)
    er = exp(-r * T)
    hs = h / s

    def xx(ratio: float) -> float:
        return log(ratio) / vol + (1.0 + mu) * vol

    x1, x2 = xx(s / k), xx(s / h)
    y1, y2 = xx(h * h / (s * k)), xx(h / s)

    def vanilla_like(x: float) -> float:
        return s * ebr * _cdf(x) - k * er * _cdf(x - vol)

    a = vanilla_like(x1)
    bterm = vanilla_like(x2)
    c = (s * ebr * hs ** (2.0 * (mu + 1.0)) * _cdf(-y1)
         - k * er * hs ** (2.0 * mu) * _cdf(-y1 + vol))
    d = (s * ebr * hs ** (2.0 * (mu + 1.0)) * _cdf(-y2)
         - k * er * hs ** (2.0 * mu) * _cdf(-y2 + vol))
    return a - bterm + c - d


def stats(samples: np.ndarray) -> tuple[float, float, float]:
    samples = np.asarray(samples, dtype=float)
    mean = float(samples.mean())
    var = float(samples.var(ddof=1))
    return mean, sqrt(var / samples.size), var


def control_variate(y: np.ndarray, ctrl: np.ndarray, v_star: float):
    cov = np.cov(y, ctrl, ddof=1)
    var_c = float(cov[1, 1])
    beta = float(cov[0, 1] / var_c) if var_c > 0 else 0.0
    rho = float(np.corrcoef(y, ctrl)[0, 1])
    return y + beta * (v_star - ctrl), beta, rho


def _pack(samples, ko, y_plain, method: str, extra: dict | None = None) -> dict:
    price, se, var = stats(samples)
    alive = ~ko
    out = {
        "method": method,
        "price": price,
        "se": se,
        "ci95_low": price - 1.96 * se,
        "ci95_high": price + 1.96 * se,
        "knock_out": float(ko.mean()),
        "e_y_alive": float(y_plain[alive].mean()) if np.any(alive) else float("nan"),
        "variance": var,
        "rho": None,
        "beta": None,
        "eta": 1.0,
        "y_accel": 1.0,
    }
    if extra:
        out.update(extra)
    return out


def price_cell(
    case: int,
    vol_func,
    z: np.ndarray,
    mkt: Market,
    control_type: str = "vanilla",
) -> dict[str, dict]:
    """Plain, antithetic, and optional CV estimators on one shared Z.

    control_type: ``none``, ``vanilla``, ``rr_broadie``, or ``both``.
    """
    if control_type not in {"none", "vanilla", "rr_broadie", "both"}:
        raise ValueError(f"unknown control_type {control_type!r}")

    times, spots = simulate(vol_func, z, mkt)
    _, spots_m = simulate(vol_func, -z, mkt)
    y, ko = payoff(spots, times, case, mkt)
    y_m, _ = payoff(spots_m, times, case, mkt)

    plain = _pack(y, ko, y, "plain")
    anti = _pack(0.5 * (y + y_m), ko, y, "antithetic", extra={"eta": 2.0})
    out = {"plain": plain, "antithetic": anti}

    if control_type in {"vanilla", "both"}:
        vanilla = vanilla_payoff(spots, mkt)
        v_star = bs_call(mkt)
        cv_samples, beta, rho = control_variate(y, vanilla, v_star)
        out["control_vanilla"] = _pack(
            cv_samples, ko, y, "control_vanilla",
            extra={"rho": rho, "beta": beta, "v_star": v_star},
        )

    if control_type in {"rr_broadie", "both"}:
        h = rr_barrier(case, mkt)
        dt = T / max(len(times) - 1, 1)
        h_sim = broadie_h_sim(h, mkt.sigma_iv, dt)
        v_star_rr = rr_uoc_call(mkt, h)
        va = rr_broadie_payoff(spots, times, case, mkt)
        cv_samples, beta, rho = control_variate(y, va, v_star_rr)
        out["control_rr_broadie"] = _pack(
            cv_samples, ko, y, "control_rr_broadie",
            extra={
                "rho": rho, "beta": beta, "v_star": v_star_rr,
                "h": h, "h_sim": h_sim,
            },
        )

    plain_var = plain["variance"]
    for row in out.values():
        row["y_accel"] = row["eta"] * row["variance"] / plain_var if plain_var > 0 else float("nan")
    return out


def run_matrix(
    n_paths: int = 4000,
    seed: int = SEED,
    mkt: Market | None = None,
    control_type: str = "vanilla",
) -> list[dict]:
    """3 cases x 2 vols x methods. (plain, antithetic, vanilla CV)."""
    mkt = mkt or load_market()
    vol_local = local_vol(mkt.surface)
    vol_const = const_vol(mkt.sigma_iv)
    z_daily = np.random.default_rng(seed).standard_normal((n_paths, N_DAILY))
    z_weekly = np.random.default_rng(seed + 1).standard_normal((n_paths, N_WEEKLY))

    rows = []
    for case in (1, 2, 3):
        z = z_weekly if case == 3 else z_daily
        for vol_name, vol_func in (("constant", vol_const), ("local", vol_local)):
            cell = price_cell(case, vol_func, z, mkt, control_type=control_type)
            for method, row in cell.items():
                row = dict(row)
                row.update(case=case, vol_model=vol_name, n_paths=n_paths)
                rows.append(row)
    return rows


def format_table(rows: list[dict]) -> str:
    header = f"{'case':>4} {'vol':<10} {'method':<16} {'price':>9} {'SE':>7} {'KO':>7} {'y':>6} {'rho':>7}"
    lines = [header, "-" * len(header)]
    for r in rows:
        rho = "---" if r["rho"] is None else f"{r['rho']:.3f}"
        lines.append(
            f"{r['case']:4d} {r['vol_model']:<10} {r['method']:<16} "
            f"{r['price']:9.4f} {r['se']:7.4f} {100 * r['knock_out']:6.2f}% "
            f"{r['y_accel']:6.3f} {rho:>7}"
        )
    return "\n".join(lines)


CSV_FIELDS = [
    "case", "vol_model", "method", "price", "se", "ci95_low", "ci95_high",
    "knock_out", "y_accel", "rho", "beta", "v_star", "h", "h_sim",
    "e_y_alive", "eta", "n_paths",
]


def write_csv(path, rows: list[dict]) -> None:
    import csv
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {}
            for key in CSV_FIELDS:
                value = row.get(key, "")
                if value is None:
                    out[key] = ""
                elif isinstance(value, float):
                    out[key] = f"{value:.10g}"
                else:
                    out[key] = value
            writer.writerow(out)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="18-cell UOC Monte Carlo")
    parser.add_argument("--n-paths", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--csv", default="")
    parser.add_argument(
        "--control",
        choices=("none", "vanilla", "rr_broadie", "both"),
        default="vanilla",
        help="CV switch. vanilla keeps the official 18 cells; both adds RR+Broadie.",
    )
    args = parser.parse_args(argv)

    mkt = load_market()
    print(
        f"S0={mkt.s0:.2f}  K={mkt.k:.2f}  sigma_IV={mkt.sigma_iv:.4%}  "
        f"local=SSVI  N={args.n_paths}  seed={args.seed}  control={args.control}"
    )
    rows = run_matrix(args.n_paths, args.seed, mkt, control_type=args.control)
    print(format_table(rows))
    if args.csv:
        write_csv(args.csv, rows)
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
