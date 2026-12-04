import json
from datetime import datetime
import numpy as np
import pandas as pd
import yfinance as yf

# Benchmark and Nifty Sector Yahoo Finance tickers
BENCHMARKS = {
    "NIFTY50": "^NSEI",
    "NIFTY500": "^CRSLDX",
}

SECTORS = {
    "Nifty Bank": "^NSEBANK",
    "Nifty IT": "^CNXIT",
    "Nifty Auto": "^CNXAUTO",
    "Nifty Pharma": "^CNXPHARMA",
    "Nifty FMCG": "^CNXFMCG",
    "Nifty Metal": "^CNXMETAL",
    "Nifty Realty": "^CNXREALTY",
    "Nifty Energy": "^CNXENERGY",
    "Nifty Infra": "^CNXINFRA",
    "Nifty Media": "^CNXMEDIA",
    "Nifty PSU Bank": "^CNXPSUBANK",
    "Nifty Fin Service": "NIFTY_FIN_SERVICE.NS",
}

def calculate_rrg(asset_close: pd.Series, bench_close: pd.Series, window: int = 10):
    """Computes JdK-style normalized RS-Ratio (X) and RS-Momentum (Y) centered at 100."""
    df = pd.DataFrame({"asset": asset_close, "bench": bench_close}).dropna()
    if len(df) < window * 2:
        return []

    # 1. Raw Relative Strength
    rs = 100.0 * (df["asset"] / df["bench"])

    # 2. Strength Trend (RS-Ratio) via rolling Z-score
    rs_mean = rs.rolling(window=window).mean()
    rs_std = rs.rolling(window=window).std(ddof=0).replace(0, np.nan)
    rs_ratio = 100.0 + ((rs - rs_mean) / rs_std)

    # 3. Strength Momentum (RS-Momentum) via Rate of Change of RS-Ratio
    roc = rs_ratio.pct_change() * 100.0
    roc_mean = roc.rolling(window=window).mean()
    roc_std = roc.rolling(window=window).std(ddof=0).replace(0, np.nan)
    rs_momentum = 100.0 + ((roc - roc_mean) / roc_std)

    out = pd.DataFrame({
        "date": df.index.strftime("%Y-%m-%d"),
        "x": rs_ratio.round(2),
        "y": rs_momentum.round(2),
    }).dropna()

    return out.to_dict(orient="records")

def build_dataset(interval: str, period: str):
    all_tickers = list(BENCHMARKS.values()) + list(SECTORS.values())
    raw = yf.download(all_tickers, period=period, interval=interval, auto_adjust=True, progress=False)
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw

    result = {}
    for bench_key, bench_ticker in BENCHMARKS.items():
        if bench_ticker not in closes.columns:
            continue

        bench_series = closes[bench_ticker].dropna()
        sectors_out = {}

        for sector_name, sector_ticker in SECTORS.items():
            if sector_ticker in closes.columns:
                points = calculate_rrg(closes[sector_ticker], bench_series, window=10)
                if points:
                    sectors_out[sector_name] = points

        result[bench_key] = {
            "benchmark": [
                {"date": d.strftime("%Y-%m-%d"), "close": round(float(v), 2)}
                for d, v in bench_series.items()
            ],
            "sectors": sectors_out,
        }
    return result

def main():
    payload = {
        "updated_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "weekly": build_dataset(interval="1wk", period="2y"),
        "daily": build_dataset(interval="1d", period="1y"),
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print("Successfully updated data.json")

if __name__ == "__main__":
    main()