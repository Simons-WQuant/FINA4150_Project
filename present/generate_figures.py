#!/usr/bin/env python3
"""Slide figures for the Monte Carlo stage Beamer deck."""

from __future__ import annotations

import sys
from math import exp, log, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "surface"))

from vol_surface import build_surface

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Metropolis-like palette
DARK = "#23373B"
TEAL = "#1A6B7A"
ORANGE = "#EB811B"
BLUE = "#3D5A80"
GREEN = "#2A9D8F"
GRAY = "#6B7C80"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial"],
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.edgecolor": DARK,
    "axes.labelcolor": DARK,
    "axes.linewidth": 0.8,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E4E8E9",
    "grid.linewidth": 0.7,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

S0 = 7323.63
R, Q, T = 0.039, 0.011636, 0.5
K = 1.05 * S0
B115, B125 = 1.15 * S0, 1.25 * S0
SIGMA = 0.182393
N_DAILY, N_WEEKLY = 126, 26
HALF = 0.25


def barrier_levels(times: np.ndarray, case: int) -> np.ndarray:
    times = np.asarray(times, dtype=float)
    if case == 1:
        levels = np.full(times.shape, np.inf)
        levels[times >= HALF] = B115
        return levels
    if case == 2:
        return np.where(times < HALF, B115, B125)
    return B115 + (B125 - B115) * (times / T)


def gbm_paths(n_paths: int, n_steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    times = np.linspace(0.0, T, n_steps + 1)
    spots = np.empty((n_paths, n_steps + 1))
    spots[:, 0] = S0
    drift = (R - Q - 0.5 * SIGMA ** 2) * dt
    shock = SIGMA * sqrt(dt)
    for i in range(n_steps):
        spots[:, i + 1] = spots[:, i] * np.exp(drift + shock * z[:, i])
    return times, spots


def fig_barriers() -> None:
    times_d, spots_d = gbm_paths(8, N_DAILY, 4150)
    times_w, spots_w = gbm_paths(8, N_WEEKLY, 4151)
    panels = [
        (times_d, spots_d, 1, "Case 1 — 115% in last 3M, daily"),
        (times_d, spots_d, 2, "Case 2 — 115% then 125%, daily"),
        (times_w, spots_w, 3, "Case 3 — 115% to 125%, weekly"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.5), sharey=True)
    for ax, (times, spots, case, title) in zip(axes, panels):
        levels = barrier_levels(times, case)
        finite = np.isfinite(levels)
        for row in spots:
            ax.plot(times, row, color=BLUE, alpha=0.55, lw=1.0)
        ax.plot(times[finite], levels[finite], color=ORANGE, lw=2.2, label="Barrier")
        ax.axhline(K, color=GRAY, ls=":", lw=1.1, label="Strike")
        ax.set_title(title, color=DARK, pad=8)
        ax.set_xlabel("t (years)")
        ax.set_xlim(0, T)
    axes[0].set_ylabel("Spot")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "barriers.png")
    plt.close(fig)


def fig_localvol() -> None:
    surface = build_surface(method="cubic_spline")
    spots = S0 * np.linspace(0.85, 1.28, 160)

    def loc(t, s):
        t_use = min(max(float(t), 1e-9), float(surface.max_maturity))
        y = np.log(np.maximum(s, 1e-12) / surface.forward(t_use))
        var = np.asarray(surface.local_variance(t_use, y), dtype=float)
        iv = np.asarray(surface.implied_vol(t_use, y), dtype=float)
        good = np.isfinite(var) & (var > 0)
        var = np.where(good, var, np.maximum(iv, 1e-4) ** 2)
        return np.sqrt(np.maximum(var, 1e-8))

    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    styles = [("1M", 30 / 365, TEAL), ("3M", 0.25, BLUE), ("6M", T, ORANGE)]
    for label, t, color in styles:
        ax.plot(spots / S0, loc(t, spots), color=color, lw=2.0, label=label)
    ax.axvline(1.05, color=GRAY, ls="--", lw=1.0)
    ax.axvline(1.15, color=ORANGE, ls="--", lw=1.0, alpha=0.85)
    ax.axvline(1.25, color="#C44E1A", ls="--", lw=1.0, alpha=0.85)
    ax.text(1.05, 0.88, "K", ha="center", va="bottom", color=GRAY, fontsize=9, transform=ax.get_xaxis_transform())
    ax.text(1.15, 0.88, "115%", ha="center", va="bottom", color=ORANGE, fontsize=9, transform=ax.get_xaxis_transform())
    ax.text(1.25, 0.88, "125%", ha="center", va="bottom", color="#C44E1A", fontsize=9, transform=ax.get_xaxis_transform())
    ax.set_xlabel(r"$S/S_0$")
    ax.set_ylabel(r"$\sigma_{\mathrm{loc}}(t,S)$")
    ax.set_ylim(0.08, 0.92)
    ax.legend(loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "localvol.png")
    plt.close(fig)


def load_matrix():
    import csv
    path = ROOT / "monte_carlo" / "results" / "matrix_18cell.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run monte_carlo/run_production_mc.py first; missing {path}")
    rows = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            for key in ("price", "se", "y_accel", "knock_out", "rho", "beta", "e_y_alive"):
                row[key] = float(row[key]) if row[key] else None
            row["case"] = int(row["case"])
            rows.append(row)
    return rows


def pick(rows, case, vol, method):
    return next(r for r in rows if r["case"] == case and r["vol_model"] == vol
                and r["method"] == method)


def fig_ko(rows) -> None:
    cases = ["Case 1", "Case 2", "Case 3"]
    const = np.array([pick(rows, c, "constant", "plain")["knock_out"] * 100 for c in (1, 2, 3)])
    local = np.array([pick(rows, c, "local", "plain")["knock_out"] * 100 for c in (1, 2, 3)])
    x = np.arange(3)
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bars_c = ax.bar(x - w / 2, const, w, color=BLUE, label="Constant vol")
    bars_l = ax.bar(x + w / 2, local, w, color=ORANGE, label="Cubic local vol")
    for bars in (bars_c, bars_l):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.45,
                    f"{bar.get_height() + 1e-9:.1f}%", ha="center", va="bottom", color=DARK, fontsize=9)
    ax.set_xticks(x, cases)
    ax.set_ylabel("Knock-out rate (%)")
    ax.set_ylim(0, 32)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "ko_rates.png")
    plt.close(fig)


def fig_prices(rows) -> None:
    cases = ["Case 1", "Case 2", "Case 3"]
    const = np.array([pick(rows, c, "constant", "plain")["price"] for c in (1, 2, 3)])
    local = np.array([pick(rows, c, "local", "plain")["price"] for c in (1, 2, 3)])
    se_c = np.array([pick(rows, c, "constant", "plain")["se"] for c in (1, 2, 3)])
    se_l = np.array([pick(rows, c, "local", "plain")["se"] for c in (1, 2, 3)])
    x = np.arange(3)
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(x - w / 2, const, w, yerr=1.96 * se_c, capsize=4,
           color=BLUE, label="Constant vol", error_kw={"ecolor": DARK, "elinewidth": 1})
    ax.bar(x + w / 2, local, w, yerr=1.96 * se_l, capsize=4,
           color=ORANGE, label="Cubic local vol", error_kw={"ecolor": DARK, "elinewidth": 1})
    ax.set_xticks(x, cases)
    ax.set_ylabel("Price")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "prices.png")
    plt.close(fig)


def fig_se(rows) -> None:
    labels = ["Plain", "Antithetic", "Vanilla CV"]
    methods = ["plain", "antithetic", "control_vanilla"]
    ses = [pick(rows, 1, "local", m)["se"] for m in methods]
    ys = [pick(rows, 1, "local", m)["y_accel"] for m in methods]
    colors = [BLUE, GREEN, ORANGE]
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    bars = ax.bar(labels, ses, color=colors, width=0.62)
    ax.set_ylabel("Standard error")
    ymax = max(ses) * 1.22
    for bar, y in zip(bars, ys):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012 * ymax,
                f"$y={y:.2f}$", ha="center", va="bottom", color=DARK, fontsize=10)
    ax.set_ylim(0, ymax)
    fig.tight_layout()
    fig.savefig(OUT / "se_methods.png")
    plt.close(fig)


def fig_efficiency(rows) -> None:
    cases = [1, 2, 3]
    x = np.arange(len(cases))
    w = 0.18
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.55), sharey=True)
    specs = [
        (axes[0], "constant", "Constant vol"),
        (axes[1], "local", "Cubic local vol"),
    ]
    series = [
        ("antithetic", "Antithetic", GREEN, -1.5),
        ("control_vanilla", "Vanilla CV", ORANGE, 1.5),
    ]
    for ax, vol, title in specs:
        ax.axhline(1.0, color=GRAY, ls=":", lw=1.1)
        for method, label, color, shift in series:
            ys = [pick(rows, c, vol, method)["y_accel"] for c in cases]
            xpos = x + shift * w / 2
            bars = ax.bar(xpos, ys, w, color=color, label=label)
            for bar, yv in zip(bars, ys):
                ax.text(bar.get_x() + bar.get_width() / 2, yv + 0.02,
                        f"{yv:.2f}", ha="center", va="bottom", color=DARK, fontsize=8)
        ax.set_xticks(x, [f"Case {c}" for c in cases])
        ax.set_title(title, color=DARK, pad=8)
        ax.set_ylim(0, 1.22)
    axes[0].set_ylabel(r"work $\times$ variance $y$")
    axes[1].legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "efficiency.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_barriers()
    fig_localvol()
    matrix = load_matrix()
    fig_prices(matrix)
    fig_ko(matrix)
    fig_se(matrix)
    fig_efficiency(matrix)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
