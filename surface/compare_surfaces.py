"""Run a like-for-like PCHIP versus cubic-spline surface comparison.

The default run uses the prepared 10 December 2026 quote set.
Pass --input with a revised CSV and --data-label updated when it arrives.
Barrier prices are imported from the Monte Carlo teammate's shared-settings
table; blank prices remain pending rather than being inferred from surfaces.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from vol_surface import DEFAULT_INPUT, build_surface, generate_outputs


DEFAULT_COMPARISON_OUTPUT = Path(__file__).with_name("vol_surface_comparison_2026-12-10_v2_clean25")
CASES = ("case1", "case2", "case3")
ESTIMATORS = ("simple", "antithetic", "control_variate")
PRICE_FIELDS = ("input_sha256", "case", "estimator", "pchip_price", "pchip_se", "cubic_spline_price",
                "cubic_spline_se", "paired_difference_se", "n_paths", "seed", "time_steps", "monitoring")


def _write_csv(path: Path, headers: tuple[str, ...] | list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


def _value(value: float | None, decimals: int = 5) -> str:
    return "invalid" if value is None or not math.isfinite(value) else f"{value:.{decimals}f}"


def _safe_local_vol(surface, t: float, spot: float) -> float | None:
    try:
        result = float(surface.sigma_loc(t, spot))
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def _weighted_fit_rmse(report: dict[str, object]) -> float:
    quality = report["fit_quality"]
    n = sum(row["n_surface_points"] for row in quality)
    return math.sqrt(sum(row["n_surface_points"]*row["rmse_iv"]**2 for row in quality)/n)


def _write_difference_plot(pchip, cubic, path: Path) -> dict[str, float | int]:
    """Plot cubic minus PCHIP local vol on the common comparison grid."""
    times = np.linspace(0.001, min(pchip.max_maturity, cubic.max_maturity), 100)
    moneyness = np.linspace(-0.35, 0.25, 121)
    tt, yy = np.meshgrid(times, moneyness, indexing="ij")
    vp = np.asarray(pchip.local_variance(tt, yy))
    vc = np.asarray(cubic.local_variance(tt, yy))
    valid = np.isfinite(vp) & np.isfinite(vc) & (vp > 0) & (vc > 0)
    difference = np.full(vp.shape, np.nan)
    difference[valid] = np.sqrt(vc[valid]) - np.sqrt(vp[valid])
    finite = difference[np.isfinite(difference)]
    scale = float(np.quantile(np.abs(finite), 0.98)) if len(finite) else 1.0
    scale = max(scale, 1e-8)
    left, right, top, bottom = 72, 780, 58, 500
    cell_width = (right-left)/len(moneyness)
    cell_height = (bottom-top)/len(times)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="570" viewBox="0 0 900 570">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="450" y="28" text-anchor="middle" font-family="Arial" font-size="18">Cubic spline minus PCHIP local volatility</text>']
    for i in range(len(times)):
        for j in range(len(moneyness)):
            value = difference[i, j]
            if not math.isfinite(value):
                color = "#9ca3af"
            else:
                z = float(np.clip(value/scale, -1, 1))
                if z >= 0:
                    color = f"#{255:02x}{int(255-185*z):02x}{int(255-185*z):02x}"
                else:
                    color = f"#{int(255+185*z):02x}{int(255+185*z):02x}{255:02x}"
            svg.append(f'<rect x="{left+j*cell_width:.2f}" y="{bottom-(i+1)*cell_height:.2f}" '
                       f'width="{cell_width+0.2:.2f}" height="{cell_height+0.2:.2f}" fill="{color}"/>')
    for y in np.linspace(-0.35, 0.25, 7):
        x = left+(y+0.35)/0.6*(right-left)
        svg.append(f'<text x="{x:.2f}" y="{bottom+19}" text-anchor="middle" font-family="Arial" font-size="11">{y:.2f}</text>')
    for t in np.linspace(0, times[-1], 6):
        y = bottom-t/times[-1]*(bottom-top)
        svg.append(f'<text x="{left-9}" y="{y+4:.2f}" text-anchor="end" font-family="Arial" font-size="11">{t:.2f}</text>')
    svg.extend([f'<text x="{(left+right)/2}" y="545" text-anchor="middle" font-family="Arial" font-size="13">Log-forward moneyness y</text>',
                '<text x="20" y="280" transform="rotate(-90 20 280)" text-anchor="middle" font-family="Arial" font-size="13">Maturity T (years)</text>',
                '<text x="806" y="124" font-family="Arial" font-size="11" fill="#b91c1c">Red: cubic higher</text>',
                '<text x="806" y="145" font-family="Arial" font-size="11" fill="#1d4ed8">Blue: cubic lower</text>',
                '<text x="806" y="166" font-family="Arial" font-size="11" fill="#6b7280">Gray: invalid</text>',
                f'<text x="806" y="205" font-family="Arial" font-size="11">Scale: +/- {scale:.3f}</text>',
                '</svg>'])
    path.write_text("\n".join(svg), encoding="utf-8")
    return {"valid_grid_cells": int(np.count_nonzero(valid)),
            "invalid_grid_cells": int(np.count_nonzero(~valid)),
            "median_abs_local_vol_difference": float(np.median(np.abs(finite))) if len(finite) else None,
            "max_abs_local_vol_difference": float(np.max(np.abs(finite))) if len(finite) else None}


def _price_template(path: Path, input_sha256: str) -> None:
    if path.exists():
        return
    rows = [[input_sha256, case, estimator, "", "", "", "", "", "", "", "",
             "weekly" if case == "case3" else "daily"]
            for case in CASES for estimator in ESTIMATORS]
    _write_csv(path, PRICE_FIELDS, rows)


def _read_price_results(path: Path, input_sha256: str) -> list[dict[str, object]]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(PRICE_FIELDS)-set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Barrier price table missing columns: {sorted(missing)}")
        rows = list(reader)
    seen = set()
    result = []
    for row in rows:
        if row["input_sha256"].strip() != input_sha256:
            raise ValueError("Barrier prices were produced from a different quote CSV (SHA-256 mismatch)")
        case, estimator = row["case"].strip(), row["estimator"].strip()
        if case not in CASES or estimator not in ESTIMATORS or (case, estimator) in seen:
            raise ValueError(f"Unexpected or duplicate barrier price row: {case}, {estimator}")
        seen.add((case, estimator))
        monitoring = row["monitoring"].strip().lower()
        expected = "weekly" if case == "case3" else "daily"
        if monitoring and monitoring != expected:
            raise ValueError(f"{case} must use {expected} barrier monitoring")
        required = ("pchip_price", "pchip_se", "cubic_spline_price", "cubic_spline_se")
        completed = all(row[key].strip() for key in required)
        record: dict[str, object] = {"case": case, "estimator": estimator,
                                     "monitoring": expected, "status": "pending"}
        if completed:
            if not all(row[key].strip() for key in ("n_paths", "seed", "time_steps")):
                raise ValueError(f"Complete prices for {case}/{estimator} require shared path count, seed, and time steps")
            pp, ps, cp, cs = (float(row[key]) for key in required)
            if min(pp, ps, cp, cs) < 0 or not all(math.isfinite(v) for v in (pp, ps, cp, cs)):
                raise ValueError(f"Invalid price or standard error for {case}/{estimator}")
            paired = row["paired_difference_se"].strip()
            se = float(paired) if paired else None
            if se is not None and (se < 0 or not math.isfinite(se)):
                raise ValueError(f"Invalid difference standard error for {case}/{estimator}")
            diff = cp-pp
            record.update({"status": "complete", "pchip_price": pp, "pchip_se": ps,
                           "cubic_spline_price": cp, "cubic_spline_se": cs,
                           "difference_cubic_minus_pchip": diff, "difference_se": se,
                           "difference_se_type": "paired" if paired else "pending_paired_se",
                           "difference_ci95_low": diff-1.96*se if se is not None else None,
                           "difference_ci95_high": diff+1.96*se if se is not None else None,
                           "n_paths": int(row["n_paths"]), "seed": int(row["seed"]),
                           "time_steps": int(row["time_steps"])})
        result.append(record)
    return result


def compare_methods(csv_path: str | Path = DEFAULT_INPUT,
                    output_dir: str | Path = DEFAULT_COMPARISON_OUTPUT,
                    data_label: str = "cleaned_2026-12-10_v2_otm25",
                    price_csv: str | Path | None = None) -> dict[str, object]:
    """Generate identical-grid surface diagnostics and an optional price join."""
    csv_path = Path(csv_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    reports = {method: generate_outputs(csv_path, output_dir/method, method)
               for method in ("pchip", "cubic_spline")}
    pchip = build_surface(csv_path, "pchip")
    cubic = build_surface(csv_path, "cubic_spline")
    if not all(np.allclose(a.params, b.params, rtol=0, atol=1e-12)
               for a, b in zip(pchip.fits, cubic.fits)):
        raise RuntimeError("Interpolation methods received different expiry smile fits")
    if (pchip.spot, pchip.rate, pchip.dividend) != (cubic.spot, cubic.rate, cubic.dividend):
        raise RuntimeError("Interpolation methods received different market assumptions")
    comparison_grid = _write_difference_plot(pchip, cubic, output_dir/"local_vol_difference.svg")

    maturity_days = [30, 93, 149, 182]
    if pchip.max_maturity*365 < 182:
        maturity_days = np.linspace(min(30, pchip.max_maturity*365/4), pchip.max_maturity*365, 4).tolist()
    representatives = []
    for days in maturity_days:
        t = float(days/365)
        for multiple in (1.00, 1.05, 1.15, 1.25):
            spot = pchip.spot*multiple
            a = _safe_local_vol(pchip, t, spot)
            b = _safe_local_vol(cubic, t, spot)
            representatives.append({"days": float(days), "t_years": t, "spot_multiple": multiple,
                                    "spot": spot, "pchip_local_vol": a,
                                    "cubic_spline_local_vol": b,
                                    "cubic_minus_pchip": b-a if a is not None and b is not None else None})
    representative_headers = ("days", "t_years", "spot_multiple", "spot", "pchip_local_vol",
                              "cubic_spline_local_vol", "cubic_minus_pchip")
    _write_csv(output_dir/"representative_local_vol.csv", representative_headers,
               [[row[key] for key in representative_headers] for row in representatives])

    metric_rows = []
    for method in ("pchip", "cubic_spline"):
        r = reports[method]
        c = r["acceptance_checks"]
        metric_rows.append([method, _weighted_fit_rmse(r), c["negative_calendar_grid_cells"],
                            c["min_calendar_total_variance_increment"],
                            c["negative_strike_convexity_grid_cells"],
                            c["invalid_local_variance_grid_cells"],
                            c["min_local_variance_grid"], c["max_local_variance_grid"]])
    metric_headers = ("method", "quote_rmse_iv", "negative_calendar_cells", "min_calendar_increment",
                      "negative_strike_convexity_cells", "invalid_local_variance_cells",
                      "min_local_variance", "max_local_variance")
    _write_csv(output_dir/"method_comparison.csv", metric_headers, metric_rows)

    template = output_dir/f"barrier_price_results_template_{input_sha256[:8]}.csv"
    _price_template(template, input_sha256)
    prices = _read_price_results(Path(price_csv) if price_csv else template, input_sha256)
    price_headers = ("case", "estimator", "monitoring", "status", "pchip_price", "pchip_se",
                     "cubic_spline_price", "cubic_spline_se", "difference_cubic_minus_pchip",
                     "difference_se", "difference_se_type", "difference_ci95_low", "difference_ci95_high",
                     "n_paths", "seed", "time_steps")
    _write_csv(output_dir/"barrier_price_comparison.csv", price_headers,
               [[row.get(key, "") for key in price_headers] for row in prices])

    result = {"data_label": data_label, "input_csv": str(csv_path),
              "input_sha256": input_sha256,
              "same_expiry_smile_fits": True, "same_rate_dividend_spot": True,
              "grid_moneyness_min": -0.35, "grid_moneyness_max": 0.25,
              "max_maturity_years": pchip.max_maturity,
              "reports": {method: str(output_dir/method/"surface_report.json") for method in reports},
              "methods": {method: {"fit_rmse_iv": _weighted_fit_rmse(reports[method]),
                                   "acceptance_checks": reports[method]["acceptance_checks"]}
                          for method in reports},
              "representative_local_vol": representatives, "difference_grid": comparison_grid,
              "barrier_prices": prices, "complete_price_rows": sum(row["status"] == "complete" for row in prices),
              "pricing_input": str(Path(price_csv).resolve()) if price_csv else None,
              "pricing_template": str(template)}
    (output_dir/"method_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    provisional = data_label.startswith("provisional")
    status_line = ("The current quote set is provisional until revised data and teammate Monte Carlo prices are supplied."
                   if provisional else "These results use the supplied quote file; teammate Monte Carlo prices are reported when provided.")
    md = [f"# Surface interpolation comparison: {data_label}", "",
          f"Input: `{csv_path.name}` (SHA-256 `{result['input_sha256'][:16]}...`).",
          "Both methods use the same consolidated quotes, tanh expiry fits, rate/dividend assumptions, and evaluation grid.",
          status_line, "",
          "## Surface diagnostics", "",
          "| Method | IV fit RMSE | Calendar violations | Strike convexity violations | Invalid local variance cells |",
          "|---|---:|---:|---:|---:|"]
    for row in metric_rows:
        md.append(f"| {row[0]} | {row[1]:.4f} | {row[2]} | {row[4]} | {row[5]} |")
    md.extend(["", "The quoted RMSE is in volatility units. Calendar, strike convexity, and local-vol checks use the same maturity/moneyness grid.",
               "Cells with invalid local variance are shaded gray in each local-volatility plot and raise `ValueError` through `sigma_loc(t, S)`.", "",
               "## Representative local volatility", "",
               "| Days | Spot / S0 | PCHIP | Cubic spline | Cubic - PCHIP |",
               "|---:|---:|---:|---:|---:|"])
    for row in representatives:
        md.append(f"| {row['days']:.0f} | {row['spot_multiple']:.2f} | {_value(row['pchip_local_vol'])} | {_value(row['cubic_spline_local_vol'])} | {_value(row['cubic_minus_pchip'])} |")
    md.extend(["", "## Barrier prices", "",
               "| Case | Estimator | PCHIP price (SE) | Cubic price (SE) | Cubic - PCHIP (95% CI) |",
               "|---|---|---:|---:|---:|"])
    for row in prices:
        if row["status"] == "complete":
            p = f"{row['pchip_price']:.4f} ({row['pchip_se']:.4f})"
            c = f"{row['cubic_spline_price']:.4f} ({row['cubic_spline_se']:.4f})"
            if row["difference_se"] is not None:
                d = f"{row['difference_cubic_minus_pchip']:.4f} [{row['difference_ci95_low']:.4f}, {row['difference_ci95_high']:.4f}]"
            else:
                d = f"{row['difference_cubic_minus_pchip']:.4f} (paired CI pending)"
        else:
            p = c = d = "pending teammate Monte Carlo"
        md.append(f"| {row['case']} | {row['estimator']} | {p} | {c} | {d} |")
    md.extend(["", "## Conclusion", ""])
    upper_short = next(row for row in representatives if row["spot_multiple"] == 1.25)
    upper_long = next(row for row in reversed(representatives) if row["spot_multiple"] == 1.25)
    if upper_short["cubic_minus_pchip"] is not None and upper_long["cubic_minus_pchip"] is not None:
        md.append(f"At 125% of spot, cubic spline changes local volatility by {upper_short['cubic_minus_pchip']:+.3f} at {upper_short['days']:.0f} days and {upper_long['cubic_minus_pchip']:+.3f} at {upper_long['days']:.0f} days. The same expiry smiles therefore lead to different local-vol dynamics between tenors.")
    invalid_pchip = reports["pchip"]["acceptance_checks"]["invalid_local_variance_grid_cells"]
    invalid_cubic = reports["cubic_spline"]["acceptance_checks"]["invalid_local_variance_grid_cells"]
    if invalid_pchip or invalid_cubic:
        md.append(f"PCHIP has {invalid_pchip} and cubic spline has {invalid_cubic} non-positive or non-finite local-variance grid cells. `sigma_loc` raises at these points. Neither current surface is suitable for unrestricted Monte Carlo paths; resolve the quote/fit arbitrage first.")
    else:
        md.append("Both surfaces have positive finite local variance on the checked grid.")
    if pchip.fits[-1].sparse_atm_anchor:
        md.append("The six-month smile has only sparse near-ATM quotes. Upper-wing local vol, especially near the 125% barrier, depends on the documented last-tenor shape extension.")
    if not result["complete_price_rows"]:
        md.append(f"Barrier price differences and Monte Carlo uncertainty remain pending. After both surfaces pass the checks, fill `{template.name}` and rerun with `--prices`.")
    else:
        completed = [row for row in prices if row["status"] == "complete"]
        largest = max(completed, key=lambda row: abs(row["difference_cubic_minus_pchip"]))
        md.append(f"The largest supplied barrier-price difference is {largest['difference_cubic_minus_pchip']:+.4f} for {largest['case']}/{largest['estimator']} (cubic minus PCHIP).")
        md.append("Price-difference confidence intervals require the paired payoff standard error from the shared simulation shocks.")
    (output_dir/"method_comparison.md").write_text("\n".join(md)+"\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Quote CSV to compare")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_COMPARISON_OUTPUT)
    parser.add_argument("--data-label", default="cleaned_2026-12-10_v2_otm25")
    parser.add_argument("--prices", type=Path, help="Completed Monte Carlo price comparison CSV")
    args = parser.parse_args()
    result = compare_methods(args.input, args.output_dir, args.data_label, args.prices)
    print(json.dumps({"data_label": result["data_label"], "output_dir": str(args.output_dir),
                      "complete_price_rows": result["complete_price_rows"],
                      "methods": result["methods"]}, indent=2))


if __name__ == "__main__":
    main()

