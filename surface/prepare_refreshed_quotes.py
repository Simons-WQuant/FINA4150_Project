"""Prepare the refreshed 10 December v2 quotes for the six-month project.

Use the single refreshed snapshot through 189 days, preserving its midpoint
prices and finite IVs. Rebuild the erroneous Forward field from spot and the
CSV's fixed rate/dividend assumptions. Preserve RawForward for audit.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).with_name("Input")
SOURCE = ROOT / "new_spx_data_2026-12-10_v2.csv"
OUTPUT = ROOT / "spx_vol_surface_calibration_2026-12-10_v2.csv"
REPORT = ROOT / "spx_vol_surface_calibration_2026-12-10_v2_qa.json"
FIELDS = ("Ticker", "DTE", "T", "K", "OptionType", "S0", "Forward",
          "r", "q", "Bid", "Ask", "MidPrice", "IV", "LogMoneyness",
          "TotalVar", "SourceFile", "RawForward", "RawLogMoneyness")


def _cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2))


def _black_scholes(row: dict[str, str], iv: float) -> float:
    s, k, t, r, q = (float(row[c]) for c in ("S0", "K", "T", "r", "q"))
    d1 = (math.log(s / k) + (r - q + iv * iv / 2) * t) / (iv * math.sqrt(t))
    d2 = d1 - iv * math.sqrt(t)
    call = s * math.exp(-q * t) * _cdf(d1) - k * math.exp(-r * t) * _cdf(d2)
    if row["OptionType"].strip().upper() == "C":
        return call
    return call - s * math.exp(-q * t) + k * math.exp(-r * t)


def prepare() -> dict[str, object]:
    selected = []
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    raw_forward_errors: dict[int, list[float]] = defaultdict(list)
    for path, keep in ((SOURCE, lambda d: d <= 189),):
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                dte = int(row["DTE"])
                if not keep(dte):
                    counts[path.name]["beyond_six_month_project_horizon"] += 1
                    continue
                counts[path.name]["selected_source_rows"] += 1
                try:
                    s, k, t, r, q, iv, mid = (float(row[c]) for c in
                        ("S0", "K", "T", "r", "q", "IV", "MidPrice"))
                    bid = float(row["Bid"]) if row["Bid"] else math.nan
                    ask = float(row["Ask"]) if row["Ask"] else math.nan
                    raw_forward = float(row["Forward"])
                except (ValueError, TypeError):
                    counts[path.name]["unparseable"] += 1
                    continue
                if not all(map(math.isfinite, (s, k, t, r, q, iv, mid))) or iv <= 0:
                    counts[path.name]["nonfinite_or_nonpositive_iv_price"] += 1
                    continue
                if min(s, k, t) <= 0 or row["OptionType"].strip().upper() not in {"C", "P"}:
                    counts[path.name]["invalid_contract"] += 1
                    continue
                # Fit only the region used by the project's -35%/+25% y grid.
                # This also avoids uninformative, extremely deep strikes.
                if not 0.65 <= k / s <= 1.35:
                    counts[path.name]["outside_calibration_strike_range"] += 1
                    continue
                if (math.isfinite(bid) and math.isfinite(ask) and
                    (bid < 0 or ask < bid or mid < bid - 0.02 or mid > ask + 0.02)):
                    counts[path.name]["bad_bid_ask"] += 1
                    continue
                discounted_s, discounted_k = s * math.exp(-q * t), k * math.exp(-r * t)
                lower = max(0.0, discounted_s - discounted_k) if row["OptionType"] == "C" else max(0.0, discounted_k - discounted_s)
                upper = discounted_s if row["OptionType"] == "C" else discounted_k
                if mid < lower - 0.02 or mid > upper + 0.02:
                    counts[path.name]["outside_option_price_bounds"] += 1
                    continue
                if abs(_black_scholes(row, iv) - mid) > max(0.02, 0.002 * mid):
                    counts[path.name]["iv_midprice_mismatch"] += 1
                    continue
                forward = s * math.exp((r - q) * t)
                if math.isfinite(raw_forward):
                    raw_forward_errors[dte].append(100 * (raw_forward / forward - 1))
                cleaned = {c: row.get(c, "") for c in FIELDS}
                cleaned.update({"Forward": repr(forward), "LogMoneyness": repr(math.log(k / forward)),
                                "TotalVar": repr(iv * iv * t), "SourceFile": path.name,
                                "RawForward": row["Forward"],
                                "RawLogMoneyness": row.get("LogMoneyness", "")})
                selected.append(cleaned)
                counts[path.name]["retained"] += 1
    selected.sort(key=lambda a: (int(a["DTE"]), float(a["K"]), a["OptionType"], a["Ticker"]))
    pairs: dict[int, dict[float, dict[str, list[dict[str, str]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list)))
    for row in selected:
        pairs[int(row["DTE"])][float(row["K"])][row["OptionType"]].append(row)
    parity_metrics = {}
    adjacent_otm_bounds = {}
    for dte, strikes in sorted(pairs.items()):
        iv_diffs, parity_residuals = [], []
        bidask_checked = bidask_violations = near_checked = near_violations = 0
        near_gaps = []
        for strike, types in strikes.items():
            if "C" not in types or "P" not in types:
                continue
            call_iv = statistics.median(float(x["IV"]) for x in types["C"])
            put_iv = statistics.median(float(x["IV"]) for x in types["P"])
            call_mid = statistics.median(float(x["MidPrice"]) for x in types["C"])
            put_mid = statistics.median(float(x["MidPrice"]) for x in types["P"])
            row = types["C"][0]
            s, t, r, q = (float(row[c]) for c in ("S0", "T", "r", "q"))
            iv_diffs.append(put_iv - call_iv)
            parity_residuals.append(call_mid - put_mid - s * math.exp(-q*t)
                                    + strike * math.exp(-r*t))
            try:
                cb = statistics.median(float(x["Bid"]) for x in types["C"]
                                       if x["Bid"] and math.isfinite(float(x["Bid"])))
                ca = statistics.median(float(x["Ask"]) for x in types["C"]
                                       if x["Ask"] and math.isfinite(float(x["Ask"])))
                pb = statistics.median(float(x["Bid"]) for x in types["P"]
                                       if x["Bid"] and math.isfinite(float(x["Bid"])))
                pa = statistics.median(float(x["Ask"]) for x in types["P"]
                                       if x["Ask"] and math.isfinite(float(x["Ask"])))
            except statistics.StatisticsError:
                continue
            target = s * math.exp(-q*t) - strike * math.exp(-r*t)
            gap = max(cb-pa-target, target-(ca-pb), 0.0)
            bidask_checked += 1
            bidask_violations += gap > 1e-6
            if 0.90 <= strike/s <= 1.25:
                near_checked += 1
                near_violations += gap > 1e-6
                near_gaps.append(gap)
        parity_metrics[str(dte)] = {
            "matched_strikes": len(iv_diffs),
            "median_put_minus_call_iv": statistics.median(iv_diffs) if iv_diffs else None,
            "median_call_put_parity_residual_index_points": statistics.median(parity_residuals)
                if parity_residuals else None,
            "bid_ask_parity_checked": bidask_checked,
            "bid_ask_parity_violations": bidask_violations,
            "target_90_to_125pct_checked": near_checked,
            "target_90_to_125pct_violations": near_violations,
            "target_median_violation_gap_index_points": statistics.median(near_gaps)
                if near_gaps else None,
        }
        # Some chains contain only OTM puts below OTM calls. Their nearest
        # strikes still imply a model-free cross-strike parity bound.
        put_strikes = [k for k, types in strikes.items() if "P" in types]
        call_strikes = [k for k, types in strikes.items() if "C" in types]
        if put_strikes and call_strikes:
            kp, kc = max(put_strikes), min(call_strikes)
            if kp < kc:
                put_mid = statistics.median(float(x["MidPrice"]) for x in strikes[kp]["P"])
                call_mid = statistics.median(float(x["MidPrice"]) for x in strikes[kc]["C"])
                row = strikes[kp]["P"][0]
                s, t, r, q = (float(row[c]) for c in ("S0", "T", "r", "q"))
                high = s * math.exp(-q*t) - kp * math.exp(-r*t)
                low = high - (kc-kp) * math.exp(-r*t)
                adjacent_otm_bounds[str(dte)] = {
                    "put_strike": kp, "call_strike": kc,
                    "observed_call_minus_put": call_mid-put_mid,
                    "no_arbitrage_lower": low, "no_arbitrage_upper": high,
                    "shortfall_below_lower": max(0.0, low-(call_mid-put_mid)),
                }
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(selected)
    report = {
        "output": str(OUTPUT),
        "output_sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        "source_sha256": {SOURCE.name: hashlib.sha256(SOURCE.read_bytes()).hexdigest()},
        "source_counts": {k: dict(v) for k, v in counts.items()},
        "retained_by_dte": dict(sorted(Counter(int(a["DTE"]) for a in selected).items())),
        "spot": sorted(float(a["S0"]) for a in selected)[len(selected) // 2],
        "rate": sorted(float(a["r"]) for a in selected)[len(selected) // 2],
        "dividend": sorted(float(a["q"]) for a in selected)[len(selected) // 2],
        "raw_forward_error_pct_by_dte": {
            str(d): {"median": sorted(v)[len(v) // 2], "max_abs": max(map(abs, v))}
            for d, v in sorted(raw_forward_errors.items())},
        "call_put_pairs_by_dte": parity_metrics,
        "adjacent_otm_cross_strike_parity_by_dte": adjacent_otm_bounds,
        "selection": "single v2 source, DTE <=189, 0.65 <= K/S0 <= 1.35",
        "forward_correction": "Forward = S0 * exp((r-q)*T); IV and MidPrice retained unchanged",
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))

