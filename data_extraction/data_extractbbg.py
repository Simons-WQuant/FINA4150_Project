from datetime import datetime, timedelta
import re
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from xbbg import blp

try:
    import xbbg
    if hasattr(xbbg, "configure"):
        xbbg.configure(key_column="security")
except Exception:
    pass

#input params
VAL_DATE = "2026-11-18"
SPOT_TICKER = "SPX Index"
RATE_TICKER = "SOFRRATE Index"

MIN_DTE=20
MAX_DTE=400
MIN_MONEYNESS= 0.70
MAX_MONEYNESS = 1.40

#helper fct
def to_pandas(obj):
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, pd.DataFrame):
        return obj
    return obj.to_pandas() if hasattr(obj, "to_pandas") else pd.DataFrame(obj)


def df_to_map(raw, end_dt=None):
    df = to_pandas(raw)
    if df.empty:
        return {}

    df = df.reset_index()
    cols = {str(c).lower(): c for c in df.columns}
    sec_col = cols.get("security") or cols.get("ticker")
    fld_col, val_col = cols.get("field"), cols.get("value")
    if not (sec_col and fld_col and val_col):
        return {}

    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=[sec_col, fld_col, val_col])

    date_col = cols.get("date")
    if date_col and end_dt is not None:
        dates = pd.to_datetime(df[date_col], errors="coerce").dt.date
        df = df.assign(_dt=dates).loc[dates.notna() & (dates <= end_dt)].sort_values("_dt")

    return {
        (str(s).strip().upper(), str(f).strip().upper()): float(v)
        for s, f, v in zip(df[sec_col], df[fld_col], df[val_col])
    }

#pull historical data from bbg
def extract_latest_bdh(tickers, flds, val_date, lookback_days=10):
    end_dt = datetime.strptime(val_date, "%Y-%m-%d").date()
    start_dt = end_dt - timedelta(days=lookback_days)
    raw = blp.bdh(
        tickers=tickers,
        flds=flds,
        start_date=start_dt.strftime("%Y-%m-%d"),
        end_date=end_dt.strftime("%Y-%m-%d"),
    )
    return df_to_map(raw, end_dt=end_dt)


#pull current data from bbg
def extract_bdp_map(tickers, flds):
    return df_to_map(blp.bdp(tickers, flds))

#calls helper-> convert to table to dict
def get_field(ticker, fld, val_date, default=np.nan):
    key = (ticker.upper(), fld.upper())
    res = extract_latest_bdh([ticker], [fld], val_date)
    if key not in res:
        res.update(extract_bdp_map([ticker], [fld]))
    return res.get(key, default)

#pull spot, dvd yield and sofr
def get_market_inputs(val_date):
    s0 = get_field(SPOT_TICKER, "PX_LAST", val_date)
    if pd.isna(s0):
        raise RuntimeError(f"No SPX spot data found on or before {val_date}.")

    q = get_field(SPOT_TICKER, "EQY_DVD_YLD_EST", val_date)
    q = float(q) / 100.0 if pd.notna(q) else 0.013
    r = get_field(RATE_TICKER, "PX_LAST", val_date, default=4.5) / 100.0
    return {"S0": float(s0), "r": float(r), "q": q}

#parse ticker to col 
def parse_option_ticker(tkr, val_dt):
    m = re.search(r"\b(\d{2}/\d{2}/\d{2})\s+([CP])(\d+(?:\.\d+)?)\b", tkr.upper())
    if not m:
        return None
    try:
        exp_dt = datetime.strptime(m.group(1), "%m/%d/%y").date()
    except ValueError:
        return None
    return exp_dt, (exp_dt - val_dt).days, m.group(2), float(m.group(3))

#pull spx option quote, filter, compute mid px
def get_option_quotes_for_surface(val_date, market):
    s0, r, q = market["S0"], market["r"], market["q"]

    chain = to_pandas(blp.bds(SPOT_TICKER, "OPT_CHAIN"))
    if chain.empty:
        raise RuntimeError("OPT_CHAIN returned no option tickers.")

    cols_map = {str(c).strip().lower(): c for c in chain.columns}
    desc_col = cols_map.get("security description")
    if desc_col is None:
        desc_col = next(
            (c for c in chain.columns if str(c).strip().lower() not in {"security", "field"}),
            chain.columns[0],
        )
    raw_tickers = list(dict.fromkeys(chain[desc_col].dropna().astype(str).str.upper().str.strip()))
    print(f"Extracted {len(raw_tickers)} option tickers. Sample: {raw_tickers[:3]}")

    val_dt = datetime.strptime(val_date, "%Y-%m-%d").date()
    records = []
    for tkr in raw_tickers:
        parsed = parse_option_ticker(tkr, val_dt)
        if not parsed:
            continue
        _, dte, cp, strike = parsed
        if MIN_DTE <= dte <= MAX_DTE and MIN_MONEYNESS <= strike / s0 <= MAX_MONEYNESS:
            records.append({"Ticker": tkr, "DTE": dte, "T": dte / 365.0, "K": strike, "OptionType": cp})

    df = pd.DataFrame(records)
    print(f"Pre-filtered to {len(df)} contracts.")
    if df.empty:
        raise RuntimeError("No option contracts matched your DTE and moneyness filters.")

    quote_flds = ["PX_BID", "PX_ASK", "PX_LAST", "PX_SETTLE", "VOLUME", "OPEN_INT"]
    quote_map = {}
    tickers = df["Ticker"].tolist()
    for i in range(0, len(tickers), 200):
        quote_map.update(extract_latest_bdh(tickers[i : i + 200], quote_flds, val_date, lookback_days=5))

    for fld, col in [
        ("PX_BID", "Bid"), ("PX_ASK", "Ask"), ("PX_LAST", "Last"),
        ("PX_SETTLE", "Settle"), ("VOLUME", "Volume"), ("OPEN_INT", "OpenInt"),
    ]:
        df[col] = [quote_map.get((t, fld), np.nan) for t in df["Ticker"]]

    valid_ba = df["Bid"].notna() & df["Ask"].notna() & (df["Ask"] >= df["Bid"]) & (df["Bid"] >= 0)
    df["MidPrice"] = np.where(valid_ba, 0.5 * (df["Bid"] + df["Ask"]), np.where(df["Settle"] > 0, df["Settle"], df["Last"]))
    df["S0"], df["r"], df["q"] = s0, r, q
    df["Forward"] = s0 * np.exp((r - q) * df["T"])

    return df[(df["T"] > 0) & (df["MidPrice"] > 0) & df["OptionType"].isin(["C", "P"])].copy()

#compute theoretical bs call/ put px
def bs_price_euro(F, K, T, r, sigma, opt_type):
    disc = np.exp(-r * T)
    if T <= 0 or sigma <= 0:
        return disc * (max(F - K, 0.0) if opt_type == "C" else max(K - F, 0.0))
    vol_t = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / vol_t
    d2 = d1 - vol_t
    if opt_type == "C":
        return disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))

# solve for IV
def invert_iv(price, F, K, T, r, opt_type):
    disc = np.exp(-r * T)
    intrinsic = disc * (max(F - K, 0.0) if opt_type == "C" else max(K - F, 0.0))
    upper = disc * (F if opt_type == "C" else K)
    if price <= intrinsic + 1e-10 or price >= upper - 1e-10:
        return np.nan
    try:
        return brentq(lambda s: bs_price_euro(F, K, T, r, s, opt_type) - price, 1e-4, 3.0, xtol=1e-8)
    except ValueError:
        return np.nan

#pipeline to find vol surface coordinate
def surface_input_data(val_date, prefer_otm=True):
    market = get_market_inputs(val_date)
    quotes = get_option_quotes_for_surface(val_date, market)

    if prefer_otm:
        mask = ((quotes["OptionType"] == "P") & (quotes["K"] < quotes["Forward"])) | (
            (quotes["OptionType"] == "C") & (quotes["K"] >= quotes["Forward"])
        )
    else:
        mask = quotes["OptionType"] == "C"
    quotes = quotes[mask].copy()

    quotes["IV"] = [invert_iv(r.MidPrice, r.Forward, r.K, r.T, r.r, r.OptionType) for r in quotes.itertuples()]
    quotes = quotes[quotes["IV"].between(0.02, 2.5, inclusive="neither")].copy()
    quotes["LogMoneyness"] = np.log(quotes["K"] / quotes["Forward"])
    quotes["TotalVar"] = quotes["IV"] ** 2 * quotes["T"]

    cols = [
        "Ticker", "DTE", "T", "K", "OptionType", "S0", "Forward",
        "r", "q", "Bid", "Ask", "MidPrice", "IV", "LogMoneyness", "TotalVar",
    ]
    return quotes[cols].sort_values(["T", "LogMoneyness"]).reset_index(drop=True)


if __name__ == "__main__":
    surface_df = surface_input_data(VAL_DATE, prefer_otm=True)
    print(surface_df.head(15))
    print(f"\nUsable (K, T) points across {surface_df['DTE'].nunique()} expiries: {len(surface_df)}")

    out_file = f"spx_vol_surface_inputs_{VAL_DATE}.csv"
    surface_df.to_csv(out_file, index=False)
    print(f"Saved to {out_file}")