"""Fit an SPX implied-volatility surface and derive Dupire local volatility.

The implementation follows the tanh smile in L7 - VolatilitySurface.pdf.
Fitted tanh smiles are connected across maturities with either PCHIP or a
cubic spline of total variance. Both use identical calendar-adjusted tenor
nodes. It uses only NumPy and the Python standard library. The public API is
``build_surface(path, method="pchip")`` followed by ``surface.sigma_loc(t, spot)``.

Times are ACT/365 years, rates and dividend yields are continuously
compounded and constant within each CSV, and ``t`` is measured from its
valuation date.  When the final expiry is sparse, its ATM variance is anchored
to quotes and smile shape is extrapolated from prior expiries.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


PARAMETER_NAMES = ("atm_variance", "skew", "curvature", "wing_decay")
METHODS = ("pchip", "cubic_spline")
DEFAULT_INPUT = Path(__file__).with_name("Input") / "spx_model_input_2026-12-10_v2.csv"
DEFAULT_OUTPUT = Path(__file__).with_name("vol_surface_outputs_clean25")


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    """Vectorized standard normal CDF using only the standard library."""
    return np.fromiter(
        (0.5 * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in np.ravel(x)),
        dtype=float,
        count=np.size(x),
    ).reshape(np.shape(x))


def _smile_variance(y: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Tanh variance smile: a + b*u + c*u^2/2, u=tanh(k*y)/k."""
    a, b, c, k = params
    u = np.tanh(k * y) / k
    return a + b * u + 0.5 * c * u * u


def _fit_smile(y: np.ndarray, variance: np.ndarray, weights: np.ndarray, maturity: float) -> np.ndarray:
    """Bounded Levenberg-Marquardt fit for one expiry's tanh variance smile."""
    order = np.argsort(y)
    y, variance, weights = y[order], variance[order], weights[order]
    near_atm = np.abs(y) < 0.04
    a0 = float(np.median(variance[near_atm])) if np.any(near_atm) else float(np.median(variance))
    a0 = float(np.clip(a0, 0.0025, 1.0))
    params = np.array([a0, -0.08, 0.35, 5.0], dtype=float)
    lower = np.array([0.0025, -2.0, 0.0, 0.15])
    upper = np.array([1.0, 2.0, 10.0, 30.0])
    sqrt_w = np.sqrt(np.maximum(weights, 1e-6))
    check_y = np.linspace(min(float(np.min(y)), -0.35), max(float(np.max(y)), 0.25), 121)

    def residual(p: np.ndarray) -> np.ndarray:
        quote_error = (_smile_variance(y, p) - variance) * sqrt_w
        # Penalize negative implied density (the Dupire denominator) and
        # negative variance over the quote and project-relevant wings.
        a, b, c, k = p
        tanh = np.tanh(k * check_y)
        sech2 = 1.0 - tanh*tanh
        u = tanh/k
        v = a + b*u + 0.5*c*u*u
        vy = (b+c*u)*sech2
        vyy = c*sech2*sech2 - 2*k*(b+c*u)*tanh*sech2
        w = maturity*v
        wy = maturity*vy
        wyy = maturity*vyy
        density = (1.0 - check_y*wy/np.maximum(w, 1e-12)
            + 0.25*(-0.25 - 1.0/np.maximum(w, 1e-12)
                    + check_y*check_y/np.maximum(w*w, 1e-24))*wy*wy
            + 0.5*wyy)
        arb_penalty = 0.2*np.minimum(density-1e-4, 0.0)
        variance_penalty = 10.0*np.minimum(v-0.0025, 0.0)
        return np.r_[quote_error, arb_penalty, variance_penalty]

    damping = 1e-3
    best = float(np.dot(residual(params), residual(params)))
    for _ in range(250):
        r = residual(params)
        jac = np.empty((len(r), 4), dtype=float)
        for j in range(4):
            step = 1e-5 * max(abs(params[j]), 1.0)
            shifted = params.copy()
            shifted[j] += step
            jac[:, j] = (residual(shifted) - r) / step
        lhs = jac.T @ jac + damping * np.diag(np.maximum(np.diag(jac.T @ jac), 1e-8))
        try:
            update = np.linalg.solve(lhs, -(jac.T @ r))
        except np.linalg.LinAlgError:
            update = np.linalg.lstsq(lhs, -(jac.T @ r), rcond=None)[0]
        candidate = np.clip(params + update, lower, upper)
        score = float(np.dot(residual(candidate), residual(candidate)))
        if score < best:
            params, best = candidate, score
            damping = max(damping * 0.35, 1e-9)
            if np.linalg.norm(update) < 1e-9 * (1.0 + np.linalg.norm(params)):
                break
        else:
            damping = min(damping * 8.0, 1e12)
            if damping >= 1e12:
                break
    return params


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fritsch-Carlson shape-preserving cubic Hermite slopes."""
    h = np.diff(x)
    delta = np.diff(y) / h
    n = len(x)
    if n == 2:
        return np.array([delta[0], delta[0]])
    slopes = np.zeros(n)
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] > 0:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            slopes[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
    slopes[0] = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    if slopes[0] * delta[0] <= 0:
        slopes[0] = 0.0
    elif delta[0] * delta[1] < 0 and abs(slopes[0]) > 3.0 * abs(delta[0]):
        slopes[0] = 3.0 * delta[0]
    slopes[-1] = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
    if slopes[-1] * delta[-1] <= 0:
        slopes[-1] = 0.0
    elif delta[-1] * delta[-2] < 0 and abs(slopes[-1]) > 3.0 * abs(delta[-1]):
        slopes[-1] = 3.0 * delta[-1]
    return slopes


def _pchip_value_derivative(x: np.ndarray, y: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a PCHIP and its first derivative at points inside x's range."""
    if np.any(query < x[0] - 1e-12) or np.any(query > x[-1] + 1e-12):
        raise ValueError(f"Maturity outside fitted range [0, {x[-1]:.8g}] years")
    slopes = _pchip_slopes(x, y)
    idx = np.clip(np.searchsorted(x, query, side="right") - 1, 0, len(x) - 2)
    h = x[idx + 1] - x[idx]
    u = (query - x[idx]) / h
    y0, y1 = y[idx], y[idx + 1]
    m0, m1 = slopes[idx], slopes[idx + 1]
    h00 = 2 * u**3 - 3 * u**2 + 1
    h10 = u**3 - 2 * u**2 + u
    h01 = -2 * u**3 + 3 * u**2
    h11 = u**3 - u**2
    value = h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1
    derivative = ((6*u*u - 6*u) * y0 + (3*u*u - 4*u + 1) * h * m0
                  + (-6*u*u + 6*u) * y1 + (3*u*u - 2*u) * h * m1) / h
    return value, derivative


def _pchip_columns(x: np.ndarray, values: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PCHIP along rows of values; each column has its own query point."""
    h = np.diff(x)
    delta = np.diff(values, axis=0) / h[:, None]
    n, m = values.shape
    slopes = np.zeros_like(values)
    for i in range(1, n-1):
        same = delta[i-1]*delta[i] > 0
        w1, w2 = 2*h[i]+h[i-1], h[i]+2*h[i-1]
        denom = np.divide(w1, delta[i-1], out=np.zeros(m), where=np.abs(delta[i-1])>1e-15) + np.divide(w2, delta[i], out=np.zeros(m), where=np.abs(delta[i])>1e-15)
        slopes[i] = np.where(same, (w1+w2)/np.where(np.abs(denom)>1e-15,denom,1.0), 0.0)
    slopes[0] = ((2*h[0]+h[1])*delta[0]-h[0]*delta[1])/(h[0]+h[1])
    slopes[-1] = ((2*h[-1]+h[-2])*delta[-1]-h[-1]*delta[-2])/(h[-1]+h[-2])
    slopes[0] = np.where(slopes[0]*delta[0] <= 0, 0.0, slopes[0])
    slopes[-1] = np.where(slopes[-1]*delta[-1] <= 0, 0.0, slopes[-1])
    slopes[0] = np.where((delta[0]*delta[1] < 0) & (np.abs(slopes[0]) > 3*np.abs(delta[0])), 3*delta[0], slopes[0])
    slopes[-1] = np.where((delta[-1]*delta[-2] < 0) & (np.abs(slopes[-1]) > 3*np.abs(delta[-1])), 3*delta[-1], slopes[-1])
    # The T=0 tangent is the first expiry's implied variance smile. This
    # avoids an artificial near-zero density in the first interval.
    if abs(x[0]) < 1e-14 and x[1] > 0:
        slopes[0] = values[1] / x[1]
    idx = np.clip(np.searchsorted(x, query, side="right")-1, 0, n-2)
    col = np.arange(m)
    hi = h[idx]
    u = (query-x[idx])/hi
    y0, y1 = values[idx,col], values[idx+1,col]
    m0, m1 = slopes[idx,col], slopes[idx+1,col]
    value = ((2*u**3-3*u**2+1)*y0 + (u**3-2*u**2+u)*hi*m0
             + (-2*u**3+3*u**2)*y1 + (u**3-u**2)*hi*m1)
    derivative = ((6*u**2-6*u)*y0 + (3*u**2-4*u+1)*hi*m0
                  + (-6*u**2+6*u)*y1 + (3*u**2-2*u)*hi*m1)/hi
    return value, derivative


def _cubic_spline_columns(x: np.ndarray, values: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """C2 cubic spline of each column with a shared initial slope.

    The initial total-variance slope is the first expiry's implied variance
    smile, as in the PCHIP path. The final boundary has zero second derivative.
    The spline is otherwise unconstrained; calendar overshoot is diagnosed.
    """
    n, count = values.shape
    h = np.diff(x)
    delta = np.diff(values, axis=0) / h[:, None]
    matrix = np.zeros((n, n), dtype=float)
    rhs = np.zeros((n, count), dtype=float)
    initial_slope = delta[0]
    matrix[0, 0] = 2*h[0]
    matrix[0, 1] = h[0]
    rhs[0] = 6*(delta[0]-initial_slope)
    for i in range(1, n-1):
        matrix[i, i-1] = h[i-1]
        matrix[i, i] = 2*(h[i-1]+h[i])
        matrix[i, i+1] = h[i]
        rhs[i] = 6*(delta[i]-delta[i-1])
    matrix[-1, -1] = 1.0
    second = np.linalg.solve(matrix, rhs)
    idx = np.clip(np.searchsorted(x, query, side="right")-1, 0, n-2)
    col = np.arange(count)
    hi = h[idx]
    left = x[idx+1]-query
    right = query-x[idx]
    y0, y1 = values[idx,col], values[idx+1,col]
    m0, m1 = second[idx,col], second[idx+1,col]
    value = (m0*left**3/(6*hi) + m1*right**3/(6*hi)
             + (y0-m0*hi*hi/6)*left/hi + (y1-m1*hi*hi/6)*right/hi)
    value = np.where(query == 0.0, 0.0, value)
    derivative = (-m0*left*left/(2*hi) + m1*right*right/(2*hi)
                  + (y1-y0)/hi - (m1-m0)*hi/6)
    return value, derivative


def _read_quotes(path: Path) -> list[dict[str, float | str]]:
    required = {"T", "K", "Forward", "S0", "r", "q", "Bid", "Ask", "MidPrice", "IV", "OptionType"}
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
        rows = []
        for row in reader:
            try:
                parsed = {k: float(row[k]) for k in ("T", "K", "Forward", "S0", "r", "q", "MidPrice", "IV")}
            except (TypeError, ValueError):
                continue
            parsed["Bid"] = float(row["Bid"]) if row["Bid"].strip() else float("nan")
            parsed["Ask"] = float(row["Ask"]) if row["Ask"].strip() else float("nan")
            parsed["OptionType"] = row["OptionType"].strip().upper()
            if not all(math.isfinite(v) for k, v in parsed.items() if k not in ("OptionType", "Bid", "Ask")):
                continue
            if parsed["T"] <= 0 or parsed["K"] <= 0 or parsed["Forward"] <= 0 or parsed["IV"] <= 0:
                continue
            rows.append(parsed)
    if not rows:
        raise ValueError("No usable quotes found")
    return rows


def _group_quotes(rows: list[dict[str, float | str]]) -> tuple[list[dict[str, float]], dict[str, float | int]]:
    """Aggregate duplicate expiry/strike quotes and compute call-put diagnostics."""
    by_tk: dict[tuple[float, float], list[dict[str, float | str]]] = {}
    for row in rows:
        by_tk.setdefault((float(row["T"]), float(row["K"])), []).append(row)
    points = []
    parity_diffs = []
    wide = 0
    for (t, strike), group in sorted(by_tk.items()):
        ivs = np.array([float(r["IV"]) for r in group])
        total_vars = np.array([float(r["IV"])**2 * t for r in group])
        spreads = np.array([
            max(float(r["Ask"]) - float(r["Bid"]), 0.0) / max(abs(float(r["MidPrice"])), 1e-8)
            if math.isfinite(float(r["Ask"])) and math.isfinite(float(r["Bid"])) else float("nan")
            for r in group
        ])
        observed_spreads = spreads[np.isfinite(spreads)]
        wide += int(np.count_nonzero(observed_spreads > 0.25))
        calls = [float(r["IV"]) for r in group if r["OptionType"] == "C"]
        puts = [float(r["IV"]) for r in group if r["OptionType"] == "P"]
        if calls and puts:
            parity_diffs.append(abs(float(np.median(calls)) - float(np.median(puts))))
        ref = group[0]
        fwd = float(np.median([float(r["Forward"]) for r in group]))
        # Median total variance is robust to duplicate SPX/SPXW and call/put quotes.
        points.append({
            "T": t,
            "K": strike,
            "Forward": fwd,
            "S0": float(np.median([float(r["S0"]) for r in group])),
            "r": float(np.median([float(r["r"]) for r in group])),
            "q": float(np.median([float(r["q"]) for r in group])),
            "y": math.log(strike / fwd),
            "w": float(np.median(total_vars)),
            "iv": math.sqrt(float(np.median(total_vars)) / t),
            "rel_spread": float(np.median(observed_spreads)) if len(observed_spreads) else 0.25,
            "n_quotes": len(group),
            "n_wide": int(np.count_nonzero(observed_spreads > 0.25)),
            "n_missing_bid_ask": int(len(group)-len(observed_spreads)),
        })
    diagnostics = {
        "input_rows": len(rows),
        "surface_points": len(points),
        "duplicate_expiry_strike_groups": sum(1 for g in by_tk.values() if len(g) > 1),
        "wide_spread_quotes_over_25pct": wide,
        "call_put_comparable_points": len(parity_diffs),
        "median_abs_call_put_iv_difference": float(np.median(parity_diffs)) if parity_diffs else None,
        "max_abs_call_put_iv_difference": float(max(parity_diffs)) if parity_diffs else None,
        "quotes_missing_bid_or_ask": int(sum(p["n_missing_bid_ask"] for p in points)),
    }
    return points, diagnostics


@dataclass
class SmileFit:
    maturity: float
    params: np.ndarray
    sparse_atm_anchor: bool = False


class LocalVolSurface:
    """Interpolated tanh total-variance surface with a Dupire local-vol API."""

    def __init__(self, fits: list[SmileFit], spot: float, rate: float, dividend: float, method: str = "pchip"):
        if method not in METHODS:
            raise ValueError(f"Unknown interpolation method {method!r}; choose one of {METHODS}")
        self.fits = fits
        self.method = method
        self.spot = float(spot)
        self.rate = float(rate)
        self.dividend = float(dividend)
        self.maturities = np.array([f.maturity for f in fits], dtype=float)
        self.max_maturity = float(self.maturities[-1])
        self._time_nodes = np.r_[0.0, self.maturities]
        matrix = np.vstack([f.params for f in fits])
        # A zero-total-variance origin is obtained by setting the initial
        # instantaneous smile equal to the first observed expiry's smile.
        self._parameters = np.vstack([matrix[0], matrix])

    def forward(self, t: float | np.ndarray) -> float | np.ndarray:
        t = np.asarray(t, dtype=float)
        result = self.spot * np.exp((self.rate - self.dividend) * t)
        return float(result) if result.ndim == 0 else result

    def _params_at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values, slopes = [], []
        for j in range(4):
            v, d = _pchip_value_derivative(self._time_nodes, self._parameters[:, j], t)
            values.append(v)
            slopes.append(d)
        return np.stack(values, axis=-1), np.stack(slopes, axis=-1)

    def _w_at(self, t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Calendar-monotone interpolation of the fitted expiry smiles."""
        t, y = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(y, dtype=float))
        flat_t, flat_y = t.ravel(), y.ravel()
        if np.any(flat_t < 0) or np.any(flat_t > self.max_maturity):
            raise ValueError("Requested maturity is outside the fitted surface")
        node_w = np.zeros((len(self._time_nodes), len(flat_y)), dtype=float)
        for i, fit in enumerate(self.fits, start=1):
            node_w[i] = fit.maturity*_smile_variance(flat_y, fit.params)
        # Enforce calendar monotonicity at fixed forward moneyness before
        # interpolating. Adjustments are recorded in the report.
        adjusted = np.maximum.accumulate(node_w, axis=0)
        self.max_calendar_adjustment = max(
            getattr(self, "max_calendar_adjustment", 0.0),
            float(np.max(adjusted-node_w)),
        )
        interpolate = _pchip_columns if self.method == "pchip" else _cubic_spline_columns
        value, derivative = interpolate(self._time_nodes, adjusted, flat_t)
        return value.reshape(t.shape), derivative.reshape(t.shape)

    def total_variance(self, t: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
        """Black-Scholes total implied variance w(T, log(K/F))."""
        t, y = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(y, dtype=float))
        out, _ = self._w_at(t, y)
        return float(out) if out.ndim == 0 else out

    def implied_vol(self, t: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
        t_arr, y_arr = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(y, dtype=float))
        w = np.asarray(self.total_variance(t_arr, y_arr))
        result = np.sqrt(np.divide(w, t_arr, out=np.zeros_like(w), where=t_arr > 0))
        if np.any(t_arr == 0):
            p, _ = self._params_at(np.maximum(t_arr.ravel(), 1e-12))
            k = p[:, 3]
            u = np.tanh(k * y_arr.ravel()) / k
            result = result.ravel()
            result[t_arr.ravel() == 0] = np.sqrt(p[t_arr.ravel() == 0, 0]
                + p[t_arr.ravel() == 0, 1]*u[t_arr.ravel() == 0]
                + 0.5*p[t_arr.ravel() == 0, 2]*u[t_arr.ravel() == 0]**2).reshape(-1)
            result = result.reshape(t_arr.shape)
        return float(result) if result.ndim == 0 else result

    def local_variance(self, t: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
        """Dupire local variance from total implied variance and its derivatives."""
        t, y = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(y, dtype=float))
        if np.any(t < 0) or np.any(t > self.max_maturity):
            raise ValueError("Requested maturity is outside the fitted surface")
        # Use an infinitesimal positive time at the origin to evaluate the
        # well-defined T->0 limit without dividing by w=0.
        te = np.maximum(t, 1e-9)
        yy = y
        w, wt = self._w_at(te, yy)
        # Central differences in y use the same spacing for both methods.
        hy = 2e-4
        wp = self.total_variance(te, yy+hy)
        wm = self.total_variance(te, yy-hy)
        wy = (wp-wm)/(2*hy)
        wyy = (wp-2*w+wm)/(hy*hy)
        safe_w = np.maximum(w, 1e-14)
        denominator = (1.0 - yy*wy/safe_w
            + 0.25*(-0.25 - 1.0/safe_w + yy*yy/(safe_w*safe_w))*wy*wy
            + 0.5*wyy)
        local_var = wt / denominator
        result = local_var.reshape(t.shape)
        return float(result) if result.ndim == 0 else result

    def sigma_loc(self, t: float | np.ndarray, spot: float | np.ndarray) -> float | np.ndarray:
        """Local volatility sigma_loc(t,S), suitable for path simulation."""
        t, spot = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(spot, dtype=float))
        if np.any(spot <= 0):
            raise ValueError("Spot must be positive")
        y = np.log(spot / self.forward(t))
        variance = np.asarray(self.local_variance(t, y))
        if np.any(~np.isfinite(variance)) or np.any(variance <= 0):
            raise ValueError("Dupire local variance is non-positive or non-finite at requested point")
        result = np.sqrt(variance)
        return float(result) if result.ndim == 0 else result

    def sparse_shape_sensitivity(self) -> "LocalVolSurface":
        """Return a comparison surface that carries forward the prior smile shape."""
        fits = [SmileFit(f.maturity, f.params.copy(), f.sparse_atm_anchor) for f in self.fits]
        p = fits[-1].params.copy()
        p[1:] = fits[-2].params[1:]
        # Re-anchor ATM variance to the observed sparse-expiry variance level.
        sparse = [q for q in self._points if abs(q["T"] - fits[-1].maturity) < 1e-10]
        if sparse:
            errors = [q["w"] / q["T"] - (p[1]*math.tanh(p[3]*q["y"])/p[3]
                      + 0.5*p[2]*(math.tanh(p[3]*q["y"])/p[3])**2) for q in sparse]
            p[0] = max(float(np.median(errors)), 0.0025)
        fits[-1] = SmileFit(fits[-1].maturity, p, True)
        result = LocalVolSurface(fits, self.spot, self.rate, self.dividend, self.method)
        result._points = self._points
        return result


def _fit_points(points: list[dict[str, float]]) -> list[SmileFit]:
    maturities = sorted({p["T"] for p in points})
    grouped = {t: [p for p in points if p["T"] == t] for t in maturities}
    if len(maturities) < 4:
        raise ValueError("At least four expiries are needed to connect the volatility surface")
    fits = []
    for t in maturities[:-1]:
        group = grouped[t]
        y = np.array([p["y"] for p in group])
        var = np.array([p["w"] / t for p in group])
        # Downweight wide markets without discarding them; weights are
        # normalized to keep LM damping scale reasonably invariant.
        weight = 1.0 / np.maximum(np.array([p["rel_spread"] for p in group]), 0.015)
        weight /= np.median(weight)
        fits.append(SmileFit(t, _fit_smile(y, var, weight, t)))
    last_t = maturities[-1]
    sparse = grouped[last_t]
    last_y = np.array([p["y"] for p in sparse])
    # Revised data may provide a full six-month smile. Only borrow shape when
    # the final tenor cannot identify both sides of the smile and upper wing.
    has_full_last_smile = (len(sparse) >= 20 and np.min(last_y) <= -0.05
                           and np.max(last_y) >= math.log(1.25) - 0.03)
    if has_full_last_smile:
        obs = np.array([p["w"] / last_t for p in sparse])
        weight = 1.0 / np.maximum(np.array([p["rel_spread"] for p in sparse]), 0.015)
        weight /= np.median(weight)
        fits.append(SmileFit(last_t, _fit_smile(last_y, obs, weight, last_t)))
        return fits
    prior_t = np.array([f.maturity for f in fits[-3:]])
    prior_params = np.vstack([f.params for f in fits[-3:]])
    # Linear trend in skew/curvature/wing decay across the preceding 3 tenors.
    shape = np.array([np.polyval(np.polyfit(prior_t, prior_params[:, j], 1), last_t) for j in (1, 2, 3)])
    shape[0] = np.clip(shape[0], -2.0, 2.0)
    shape[1] = np.clip(shape[1], 0.0, 10.0)
    shape[2] = np.clip(shape[2], 0.15, 30.0)
    fixed = np.array([0.02, shape[0], shape[1], shape[2]])
    y = np.array([p["y"] for p in sparse])
    obs = np.array([p["w"] / last_t for p in sparse])
    u = np.tanh(fixed[3]*y) / fixed[3]
    atm = float(np.median(obs - fixed[1]*u - 0.5*fixed[2]*u*u))
    fixed[0] = float(np.clip(atm, 0.0025, 1.0))
    fits.append(SmileFit(last_t, fixed, True))
    return fits


def build_surface(csv_path: str | Path = DEFAULT_INPUT, method: str = "pchip") -> LocalVolSurface:
    """Read, aggregate, and fit the input quotes into a local-vol surface."""
    rows = _read_quotes(Path(csv_path))
    spot = float(np.median([float(row["S0"]) for row in rows]))
    rate = float(np.median([float(row["r"]) for row in rows]))
    dividend = float(np.median([float(row["q"]) for row in rows]))
    if any(abs(float(row["S0"])-spot) > 1e-6 or
           abs(float(row["r"])-rate) > 1e-8 or
           abs(float(row["q"])-dividend) > 1e-8 for row in rows):
        raise ValueError("Quote CSV must use one constant spot, rate and dividend yield")
    if any(abs(float(row["Forward"])-float(row["S0"])*math.exp((rate-dividend)*float(row["T"])))
           /float(row["Forward"]) > 1e-6 for row in rows):
        raise ValueError("Quote CSV forward is inconsistent with its spot/rate/dividend assumptions")
    points, diagnostics = _group_quotes(rows)
    fits = _fit_points(points)
    surface = LocalVolSurface(fits, spot, rate, dividend, method)
    surface._points = points
    surface.diagnostics = diagnostics
    surface.points = points
    return surface


def _write_csv(path: Path, headers: Iterable[str], rows: Iterable[Iterable[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def _svg_axes(title: str, width: int, height: int, xmin: float, xmax: float,
              ymin: float, ymax: float, xlabel: str, ylabel: str) -> list[str]:
    left, right, top, bottom = 72, width-28, 54, height-62
    sx = lambda x: left + (x-xmin)/(xmax-xmin)*(right-left)
    sy = lambda y: bottom - (y-ymin)/(ymax-ymin)*(bottom-top)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Arial" font-size="18">{title}</text>']
    for i in range(6):
        x = xmin+(xmax-xmin)*i/5
        y = ymin+(ymax-ymin)*i/5
        out.extend([f'<line x1="{sx(x):.2f}" y1="{top}" x2="{sx(x):.2f}" y2="{bottom}" stroke="#e5e7eb"/>',
                    f'<line x1="{left}" y1="{sy(y):.2f}" x2="{right}" y2="{sy(y):.2f}" stroke="#e5e7eb"/>',
                    f'<text x="{sx(x):.2f}" y="{bottom+20}" text-anchor="middle" font-family="Arial" font-size="11">{x:.2f}</text>',
                    f'<text x="{left-10}" y="{sy(y)+4:.2f}" text-anchor="end" font-family="Arial" font-size="11">{y:.3f}</text>'])
    out.extend([f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#111827"/>',
                f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#111827"/>',
                f'<text x="{(left+right)/2}" y="{height-12}" text-anchor="middle" font-family="Arial" font-size="13">{xlabel}</text>',
                f'<text x="18" y="{height/2}" transform="rotate(-90 18 {height/2})" text-anchor="middle" font-family="Arial" font-size="13">{ylabel}</text>'])
    return out


def _write_plots(surface: LocalVolSurface, outdir: Path) -> None:
    # Smile panels overlaid by expiry, using a common forward-moneyness axis.
    ys = np.linspace(-0.4, 0.4, 241)
    iv_values = np.array([surface.implied_vol(f.maturity, ys) for f in surface.fits])
    all_iv = [p["iv"] for p in surface.points]
    ymin = max(0.0, min(all_iv)-0.025)
    ymax = max(all_iv)+0.025
    svg = _svg_axes(f"SPX implied-volatility smiles ({surface.method})", 900, 570, -0.4, 0.4, ymin, ymax,
                    "Log-forward moneyness y = ln(K/F)", "Implied volatility")
    colors = ["#2563eb", "#dc2626", "#059669", "#9333ea", "#ea580c", "#0891b2"]
    left, right, top, bottom = 72, 872, 54, 508
    sx = lambda x: left+(x+0.4)/0.8*(right-left)
    sy = lambda y: bottom-(y-ymin)/(ymax-ymin)*(bottom-top)
    for i, fit in enumerate(surface.fits):
        x0 = 78+i*132
        color = colors[i%len(colors)]
        label = f"{fit.maturity*365:.0f}d" + (" sparse" if fit.sparse_atm_anchor else "")
        svg.append(f'<line x1="{x0}" y1="48" x2="{x0+16}" y2="48" stroke="{color}" stroke-width="2"/>')
        svg.append(f'<text x="{x0+20}" y="52" font-family="Arial" font-size="10" fill="{color}">{label}</text>')
    for i, fit in enumerate(surface.fits):
        pts = " ".join(f"{sx(y):.2f},{sy(v):.2f}" for y,v in zip(ys, iv_values[i]))
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{colors[i%len(colors)]}" stroke-width="2"/>')
        for p in surface.points:
            if abs(p["T"]-fit.maturity)<1e-10:
                svg.append(f'<circle cx="{sx(p["y"]):.2f}" cy="{sy(p["iv"]):.2f}" r="2.2" fill="{colors[i%len(colors)]}" opacity="0.35"/>')
    svg.append("</svg>")
    (outdir/"surface_smiles.svg").write_text("\n".join(svg), encoding="utf-8")

    # Heatmap utility for surface and local-volatility maps.
    tgrid = np.linspace(0.001, surface.max_maturity, 100)
    ygrid = np.linspace(-0.35, 0.25, 121)
    def heatmap(filename: str, title: str, values: np.ndarray, vmin: float, vmax: float, label: str) -> None:
        width, height = 900, 570
        left, right, top, bottom = 72, 780, 58, 500
        cellw=(right-left)/len(ygrid); cellh=(bottom-top)/len(tgrid)
        svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="450" y="28" text-anchor="middle" font-family="Arial" font-size="18">{title}</text>']
        for i in range(len(tgrid)):
            for j in range(len(ygrid)):
                v=float(values[i,j])
                if not math.isfinite(v):
                    svg.append(f'<rect x="{left+j*cellw:.2f}" y="{bottom-(i+1)*cellh:.2f}" width="{cellw+0.2:.2f}" height="{cellh+0.2:.2f}" fill="#9ca3af"/>')
                    continue
                z=min(1.0,max(0.0,(v-vmin)/max(vmax-vmin,1e-12)))
                red=int(30+225*z); blue=int(220-190*z); green=int(100+70*(1-abs(2*z-1)))
                svg.append(f'<rect x="{left+j*cellw:.2f}" y="{bottom-(i+1)*cellh:.2f}" width="{cellw+0.2:.2f}" height="{cellh+0.2:.2f}" fill="#{red:02x}{green:02x}{blue:02x}"/>')
        for y in np.linspace(-0.35,0.25,8):
            x=left+(y+0.35)/0.6*(right-left)
            svg.append(f'<text x="{x:.2f}" y="{bottom+19}" text-anchor="middle" font-family="Arial" font-size="11">{y:.2f}</text>')
        for t in np.linspace(0,surface.max_maturity,6):
            yy=bottom-t/surface.max_maturity*(bottom-top)
            svg.append(f'<text x="{left-9}" y="{yy+4:.2f}" text-anchor="end" font-family="Arial" font-size="11">{t:.2f}</text>')
        svg.extend([f'<text x="{(left+right)/2}" y="545" text-anchor="middle" font-family="Arial" font-size="13">Log-forward moneyness y</text>',
                    f'<text x="20" y="280" transform="rotate(-90 20 280)" text-anchor="middle" font-family="Arial" font-size="13">Maturity T (years)</text>',
                    f'<text x="810" y="90" font-family="Arial" font-size="12">{label}</text>'])
        for n in range(40):
            z=n/39; red=int(30+225*z); blue=int(220-190*z); green=int(100+70*(1-abs(2*z-1)))
            svg.append(f'<rect x="810" y="{110+n*8}" width="24" height="9" fill="#{red:02x}{green:02x}{blue:02x}"/>')
        svg.extend([f'<text x="842" y="118" font-family="Arial" font-size="10">{vmax:.3f}</text>',
                    f'<text x="842" y="430" font-family="Arial" font-size="10">{vmin:.3f}</text>', '</svg>'])
        (outdir/filename).write_text("\n".join(svg), encoding="utf-8")
    tmesh, ymesh = np.meshgrid(tgrid, ygrid, indexing="ij")
    ivmesh = np.asarray(surface.implied_vol(tmesh, ymesh))
    valid_iv = ivmesh[np.isfinite(ivmesh)]
    heatmap("implied_vol_surface.svg", f"Implied-volatility surface ({surface.method})", ivmesh,
            float(np.quantile(valid_iv, 0.02)), float(np.quantile(valid_iv, 0.98)), "IV")
    spotmesh = surface.forward(tmesh)*np.exp(ymesh)
    local_var = np.asarray(surface.local_variance(tmesh, ymesh))
    lvmesh = np.sqrt(np.where(np.isfinite(local_var) & (local_var > 0), local_var, np.nan))
    valid_lv = lvmesh[np.isfinite(lvmesh)]
    if not len(valid_lv):
        raise ValueError("No positive local-volatility values to plot")
    heatmap("local_vol_surface.svg", f"Dupire local volatility ({surface.method})", lvmesh,
            float(np.quantile(valid_lv, 0.02)), float(np.quantile(valid_lv, 0.98)), "Local vol")


def _arbitrage_checks(surface: LocalVolSurface) -> dict[str, float | int | bool]:
    # Local-vol checks cover the spot range from 70% to 128% of forward,
    # including the assignment's 115%-125% barriers.
    y = np.linspace(-0.35, 0.25, 281)
    t = np.linspace(0.0, surface.max_maturity, 80)
    tt, yy = np.meshgrid(t, y, indexing="ij")
    w = np.asarray(surface.total_variance(tt, yy))
    calendar_diff = np.diff(w, axis=0)
    # Convexity of discounted call prices with respect to strike throughout
    # the same maturity grid used for calendar and local-variance checks.
    convexity_min = math.inf
    convexity_negative_count = 0
    for maturity in t[1:]:
        fwd = float(surface.forward(maturity))
        strike = fwd*np.exp(y)
        var = np.asarray(surface.total_variance(maturity, y))
        root = np.sqrt(np.maximum(var, 1e-14))
        d1 = -y/root + 0.5*root
        d2 = d1-root
        call = np.exp(-surface.rate*maturity)*fwd*(_normal_cdf(d1)-np.exp(y)*_normal_cdf(d2))
        hm = strike[1:-1]-strike[:-2]
        hp = strike[2:]-strike[1:-1]
        second = 2.0*((call[2:]-call[1:-1])/hp-(call[1:-1]-call[:-2])/hm)/(hp+hm)
        convexity_min = min(convexity_min, float(np.min(second)))
        convexity_negative_count += int(np.count_nonzero(second < -1e-10))
    lv = np.asarray(surface.local_variance(tt[1:], yy[1:]))
    invalid_lv = ~np.isfinite(lv) | (lv <= 0)
    return {
        "positive_total_variance": bool(np.all(w >= -1e-12)),
        "min_calendar_total_variance_increment": float(np.min(calendar_diff)),
        "negative_calendar_grid_cells": int(np.count_nonzero(calendar_diff < -1e-10)),
        "min_call_convexity_proxy": convexity_min,
        "negative_strike_convexity_grid_cells": convexity_negative_count,
        "positive_finite_local_variance": bool(not np.any(invalid_lv)),
        "invalid_local_variance_grid_cells": int(np.count_nonzero(invalid_lv)),
        "invalid_local_variance_grid_fraction": float(np.mean(invalid_lv)),
        "min_local_variance_grid": float(np.nanmin(lv)),
        "max_local_variance_grid": float(np.nanmax(lv)),
    }


def generate_outputs(csv_path: str | Path = DEFAULT_INPUT, output_dir: str | Path = DEFAULT_OUTPUT,
                     method: str = "pchip") -> dict[str, object]:
    """Build the surface and write parameter, QA, local-vol, and SVG outputs."""
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    surface = build_surface(csv_path, method=method)
    params_rows = []
    for fit in surface.fits:
        params_rows.append([fit.maturity, fit.maturity*365, *fit.params, fit.sparse_atm_anchor])
    _write_csv(outdir/"smile_parameters.csv",
               ["T_years", "DTE_days", *PARAMETER_NAMES, "sparse_atm_anchor"], params_rows)
    quote_rows = [[p[k] for k in ("T", "K", "Forward", "y", "iv", "w", "rel_spread", "n_quotes", "n_wide")]
                  for p in surface.points]
    _write_csv(outdir/"consolidated_quotes.csv",
               ["T_years", "K", "Forward", "log_forward_moneyness", "median_IV", "median_total_variance", "median_relative_spread", "n_quotes", "n_wide_spread"], quote_rows)
    tgrid = np.linspace(0.001, surface.max_maturity, 61)
    ygrid = np.linspace(-0.35, 0.25, 101)
    lv_rows = []
    for t in tgrid:
        for y in ygrid:
            spot = float(surface.forward(t))*math.exp(y)
            try:
                lv = surface.sigma_loc(t, spot)
            except ValueError:
                lv = float("nan")
            lv_rows.append([t, spot, y, lv])
    _write_csv(outdir/"local_vol_grid.csv", ["t_years", "spot", "log_forward_moneyness", "local_vol"], lv_rows)
    checks = _arbitrage_checks(surface)
    sensitivity_rows = []
    if surface.fits[-1].sparse_atm_anchor:
        sensitivity = surface.sparse_shape_sensitivity()
        sample_t = np.array([0.25, 0.40, 0.50])
        sample_y = np.array([0.05, 0.15, math.log(1.25)-(surface.rate-surface.dividend)*0.50])
        for t, y in zip(sample_t, sample_y):
            spot = float(surface.forward(float(t)))*math.exp(float(y))
            try:
                main = surface.sigma_loc(float(t), spot)
            except ValueError:
                main = None
            try:
                alt = sensitivity.sigma_loc(float(t), spot)
            except ValueError:
                alt = None
            sensitivity_rows.append({"T_years": float(t), "y": float(y), "spot": spot,
                                     "local_vol_extrapolated_shape": main,
                                     "local_vol_carry_forward_shape": alt,
                                     "absolute_difference": abs(main-alt) if main is not None and alt is not None else None})
    _write_csv(outdir/"sparse_tenor_sensitivity.csv",
               ["T_years", "y", "spot", "local_vol_extrapolated_shape", "local_vol_carry_forward_shape", "absolute_difference"],
               [[r[k] for k in ("T_years", "y", "spot", "local_vol_extrapolated_shape", "local_vol_carry_forward_shape", "absolute_difference")] for r in sensitivity_rows])
    _write_plots(surface, outdir)
    fit_quality = []
    for fit in surface.fits:
        group = [p for p in surface.points if abs(p["T"]-fit.maturity)<1e-10]
        fitted = np.array([surface.implied_vol(fit.maturity, p["y"]) for p in group])
        observed = np.array([p["iv"] for p in group])
        fit_quality.append({"T_years": fit.maturity, "n_surface_points": len(group),
                            "rmse_iv": float(np.sqrt(np.mean((fitted-observed)**2))),
                            "max_abs_iv_error": float(np.max(np.abs(fitted-observed)))})
    report = {"input_csv": str(Path(csv_path)), "output_dir": str(outdir), "method": method,
              "valuation_spot": surface.spot, "rate": surface.rate,
              "dividend_yield": surface.dividend, "max_maturity_years": surface.max_maturity,
              "diagnostics": surface.diagnostics, "fit_quality": fit_quality,
              "max_calendar_projection_total_variance": getattr(surface, "max_calendar_adjustment", 0.0),
              "acceptance_checks": checks,
              "sparse_tenor_sensitivity": sensitivity_rows,
              "fit_parameters": [{"T": fit.maturity, **dict(zip(PARAMETER_NAMES, map(float,fit.params))),
                                  "sparse_atm_anchor": fit.sparse_atm_anchor} for fit in surface.fits]}
    (outdir/"surface_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input implied-volatility quote CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Directory for diagnostics and plots")
    parser.add_argument("--method", choices=METHODS, default="pchip", help="Maturity interpolation method")
    args = parser.parse_args()
    report = generate_outputs(args.input, args.output_dir, args.method)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

