"""Create a liquid OTM calibration input from the refreshed SPX v2 snapshot.

Run the base v2 checks first, then keep one positive-bid OTM quote per expiry
and strike with relative bid/ask spread at most 25%.  This is a quote-quality
input for calibration, not certification that its Dupire surface is arbitrage
free or suitable for Monte Carlo.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from prepare_refreshed_quotes import OUTPUT as BASE, REPORT as BASE_REPORT, prepare as prepare_base


OUTPUT = BASE.with_name("spx_model_input_2026-12-10_v2.csv")
REPORT = BASE.with_name("spx_model_input_2026-12-10_v2_cleaning_report.json")
MAX_REL_SPREAD = 0.25


def prepare() -> dict[str, object]:
    base_report = prepare_base()
    with BASE.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or ())
        rows = list(reader)
    reasons = Counter()
    candidates = []
    for row in rows:
        strike, forward = float(row["K"]), float(row["Forward"])
        kind = row["OptionType"]
        if not ((kind == "P" and strike < forward) or
                (kind == "C" and strike >= forward)):
            reasons["in_the_money_side"] += 1
            continue
        try:
            bid, ask, mid = (float(row[c]) for c in ("Bid", "Ask", "MidPrice"))
        except (TypeError, ValueError):
            reasons["missing_bid_ask"] += 1
            continue
        if not all(map(math.isfinite, (bid, ask, mid))) or bid <= 0 or ask <= bid or mid <= 0:
            reasons["nonpositive_or_invalid_bid_ask"] += 1
            continue
        relative_spread = (ask - bid) / mid
        if relative_spread > MAX_REL_SPREAD:
            reasons["relative_spread_over_25pct"] += 1
            continue
        row["RelativeSpread"] = repr(relative_spread)
        row["CalibrationSide"] = "OTM_put" if kind == "P" else "OTM_call"
        candidates.append(row)
    # Duplicate SPX/SPXW observations are not independent information.
    # Keep the narrowest relative spread, then absolute spread, then ticker.
    chosen = {}
    for row in candidates:
        key = (int(row["DTE"]), float(row["K"]))
        rank = (float(row["RelativeSpread"]),
                float(row["Ask"]) - float(row["Bid"]), row["Ticker"])
        if key not in chosen or rank < chosen[key][0]:
            chosen[key] = (rank, row)
    reasons["duplicate_expiry_strike_not_selected"] = len(candidates) - len(chosen)
    selected = [item[1] for item in chosen.values()]
    selected.sort(key=lambda x: (int(x["DTE"]), float(x["K"])))
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields + ["RelativeSpread", "CalibrationSide"])
        writer.writeheader()
        writer.writerows(selected)
    by_dte = Counter(int(x["DTE"]) for x in selected)
    coverage = defaultdict(dict)
    for dte in sorted(by_dte):
        group = [x for x in selected if int(x["DTE"]) == dte]
        for level in (1.05, 1.15, 1.25):
            coverage[str(dte)][f"within_1pct_of_{level:.2f}_S0"] = sum(
                abs(float(x["K"]) / float(x["S0"]) - level) <= 0.01 for x in group)
    report = {
        "input": str(BASE), "input_sha256": base_report["output_sha256"],
        "output": str(OUTPUT), "output_sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        "base_source_counts": base_report["source_counts"],
        "base_rows": len(rows), "additional_rejection_reasons": dict(reasons),
        "retained_rows": len(selected), "retained_by_dte": dict(sorted(by_dte.items())),
        "barrier_strike_coverage": dict(coverage),
        "max_relative_spread": MAX_REL_SPREAD,
        "selection": "OTM P if K<F, otherwise OTM C; bid>0; (ask-bid)/mid<=0.25; tightest spread per DTE/K",
        "raw_forward_error_pct_by_dte": base_report["raw_forward_error_pct_by_dte"],
        "raw_put_call_parity_by_dte": base_report["call_put_pairs_by_dte"],
        "pricing_status": "Quote-quality calibration input only; local-vol/static-arbitrage acceptance is checked separately",
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))

