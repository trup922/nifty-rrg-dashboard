import json
import math
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

# Benchmarks
BENCHMARKS = {
    "NIFTY50": "^NSEI",
    "NIFTY500": "^CRSLDX",
}

# NSE Sector Indices (Yahoo Ticker -> TradingView Symbol)
SECTORS = {
    "Nifty Bank": ("^NSEBANK", "NSE:BANKNIFTY"),
    "Nifty IT": ("^CNXIT", "NSE:CNXIT"),
    "Nifty Auto": ("^CNXAUTO", "NSE:CNXAUTO"),
    "Nifty Pharma": ("^CNXPHARMA", "NSE:CNXPHARMA"),
    "Nifty FMCG": ("^CNXFMCG", "NSE:CNXFMCG"),
    "Nifty Metal": ("^CNXMETAL", "NSE:CNXMETAL"),
    "Nifty Realty": ("^CNXREALTY", "NSE:CNXREALTY"),
    "Nifty Energy": ("^CNXENERGY", "NSE:CNXENERGY"),
    "Nifty Infra": ("^CNXINFRA", "NSE:CNXINFRA"),
    "Nifty PSU Bank": ("^CNXPSUBANK", "NSE:CNXPSUBANK"),
    "Nifty Fin Service": ("^CNXFIN", "NSE:CNXFINANCE"),
}

# Core Watchlist (Nifty Heavyweights)
WATCHLIST = [
    "RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "ITC",
    "LT", "SBIN", "BHARTIARTL", "BAJFINANCE", "M&M", "SUNPHARMA",
    "KOTAKBANK", "AXISBANK", "TATAMOTORS", "NTPC", "HCLTECH", "MARUTI"
]

# Dedicated Smallcap Leaders (Liquid Nifty Smallcap 100 stocks)
SMALLCAPS = [
    "IDBI", "RBLBANK", "WELCORP", "SONACOMS", "GLAND", "NAVINFLUOR",
    "AEGISLOG", "POONAWALLA", "ANANDRATHI", "WOCKPHARMA", "ANGELONE", "DELHIVERY",
    "NUVAMA", "LALPATHLAB", "PPLPHARMA", "STLTECH", "KARURVYSYA", "SYRMA",
    "PNBHOUSING", "CYIENT", "FSL", "CDSL", "MCX", "CAMS"
]

# Top constituent stocks (Largecap + Midcap) for Sector-to-Stock Drill-Down
SECTOR_CONSTITUENTS = {
    "Nifty Bank": [
        "HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK",
        "BANKBARODA", "PNB", "FEDERALBNK", "IDFCFIRSTB", "AUBANK", "BANDHANBNK", "CANBK"
    ],
    "Nifty IT": [
        "TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM",
        "PERSISTENT", "COFORGE", "MPHASIS", "LTTS", "KPITTECH", "OFSS", "TATAELXSI"
    ],
    "Nifty Auto": [
        "M&M", "MARUTI", "TATAMOTORS", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO",
        "TVSMOTOR", "ASHOKLEY", "BHARATFORG", "BALKRISIND", "MRF", "MOTHERSON", "EXIDEIND", "APOLLOTYRE"
    ],
    "Nifty Pharma": [
        "SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "AUROPHARMA",
        "TORNTPHARM", "ZYDUSLIFE", "ALKEM", "BIOCON", "GLENMARK", "LAURUSLABS", "GRANULES", "NATCOPHARM"
    ],
    "Nifty FMCG": [
        "ITC", "HINDUNILVR", "NESTLEIND", "BRITANNIA", "TATACONSUM", "GODREJCP",
        "DABUR", "MARICO", "COLPAL", "VBL", "UBL", "UNITDSPR", "EMAMILTD", "RADICO"
    ],
    "Nifty Metal": [
        "TATASTEEL", "HINDALCO", "JSWSTEEL", "VEDL", "JINDALSTEL", "NMDC",
        "SAIL", "NATIONALUM", "HINDCOPPER", "APLAPOLLO", "JSL", "RATNAMANI", "WELCORP"
    ],
    "Nifty Realty": [
        "DLF", "MACROTECH", "GODREJPROP", "OBEROIRLTY", "PHOENIXLTD", "PRESTIGE",
        "BRIGADE", "SOBHA", "SUNTECK", "MAHLIFE", "ANANTRAJ"
    ],
    "Nifty Energy": [
        "RELIANCE", "NTPC", "ONGC", "POWERGRID", "BPCL", "TATAPOWER",
        "IOC", "GAIL", "HINDPETRO", "ADANIGREEN", "ADANIPOWER", "NHPC", "TORNTPOWER", "PETRONET"
    ],
    "Nifty Infra": [
        "LT", "BHARTIARTL", "ULTRACEMCO", "GRASIM", "ADANIPORTS", "SIEMENS",
        "ABB", "CUMMINSIND", "INDIGO", "BHEL", "CGPOWER", "IRB", "KEC", "NCC"
    ],
    "Nifty PSU Bank": [
        "SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "INDIANB",
        "BANKINDIA", "MAHABANK", "IOB", "UCOBANK", "CENTRALBK", "PSB"
    ],
    "Nifty Fin Service": [
        "HDFCBANK", "ICICIBANK", "BAJFINANCE", "BAJAJFINSV", "JIOFIN", "PFC",
        "RECLTD", "SHRIRAMFIN", "CHOLAFIN", "MUTHOOTFIN", "SBILIFE", "HDFCLIFE", "ICICIGI", "LICHSGFIN"
    ],
}


def compute_rrg(series: pd.Series, bench: pd.Series, window: int = 10, lookback: int = 60):
    df = pd.concat([series.rename("s"), bench.rename("b")], axis=1).dropna()
    if len(df) < window * 3:
        return []

    rs = 100.0 * (df["s"] / df["b"])
    rs_mean = rs.rolling(window).mean()
    rs_std = rs.rolling(window).std(ddof=0).replace(0, np.nan)
    rs_ratio = 100.0 + ((rs - rs_mean) / rs_std)
    rs_ratio = rs_ratio.rolling(3).mean()

    roc = rs_ratio.pct_change(1) * 100.0
    roc_mean = roc.rolling(window).mean()
    roc_std = roc.rolling(window).std(ddof=0).replace(0, np.nan)
    rs_mom = 100.0 + ((roc - roc_mean) / roc_std)
    rs_mom = rs_mom.rolling(3).mean()

    out = pd.DataFrame({"x": rs_ratio, "y": rs_mom}).dropna().tail(lookback)
    points = []
    prev_x, prev_y = None, None
    for dt, row in out.iterrows():
        x, y = float(row["x"]), float(row["y"])
        if math.isnan(x) or math.isnan(y):
            continue
        speed = math.hypot(x - prev_x, y - prev_y) if prev_x is not None else 0.0
        points.append({
            "date": dt.strftime("%Y-%m-%d"),
            "x": round(x, 2),
            "y": round(y, 2),
            "speed": round(speed, 2),
        })
        prev_x, prev_y = x, y
    return points


def download_closes(tickers, period, interval):
    raw = yf.download(
        tickers=tickers,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"]
    else:
        closes = raw[["Close"]].rename(columns={"Close": tickers[0]})
    return closes


def build_bundle(closes: pd.DataFrame, bench_ticker: str):
    if bench_ticker not in closes.columns:
        return None
    bench_s = closes[bench_ticker].dropna()
    if bench_s.empty:
        return None

    bench_pts = [
        {"date": dt.strftime("%Y-%m-%d"), "close": round(float(val), 2)}
        for dt, val in bench_s.tail(60).items()
    ]

    sectors_out = {}
    for name, (yf_t, tv_sym) in SECTORS.items():
        if yf_t in closes.columns:
            pts = compute_rrg(closes[yf_t], bench_s)
            if pts:
                sectors_out[name] = {"tv": tv_sym, "points": pts}

    watchlist_out = {}
    for sym in WATCHLIST:
        yf_t = f"{sym}.NS"
        if yf_t in closes.columns:
            pts = compute_rrg(closes[yf_t], bench_s)
            if pts:
                watchlist_out[sym] = {"tv": f"NSE:{sym}", "points": pts}

    smallcaps_out = {}
    for sym in SMALLCAPS:
        yf_t = f"{sym}.NS"
        if yf_t in closes.columns:
            pts = compute_rrg(closes[yf_t], bench_s)
            if pts:
                smallcaps_out[sym] = {"tv": f"NSE:{sym}", "points": pts}

    constituents_out = {}
    for sec_name, syms in SECTOR_CONSTITUENTS.items():
        sec_dict = {}
        for sym in syms:
            yf_t = f"{sym}.NS"
            if yf_t in closes.columns:
                pts = compute_rrg(closes[yf_t], bench_s)
                if pts:
                    sec_dict[sym] = {"tv": f"NSE:{sym}", "points": pts}
        if sec_dict:
            constituents_out[sec_name] = sec_dict

    return {
        "benchmark": bench_pts,
        "sectors": sectors_out,
        "watchlist": watchlist_out,
        "smallcaps": smallcaps_out,
        "constituents": constituents_out,
    }


def main():
    all_tickers = set(BENCHMARKS.values())
    all_tickers.update(v[0] for v in SECTORS.values())
    all_tickers.update(f"{s}.NS" for s in WATCHLIST)
    all_tickers.update(f"{s}.NS" for s in SMALLCAPS)
    for syms in SECTOR_CONSTITUENTS.values():
        all_tickers.update(f"{s}.NS" for s in syms)

    ticker_list = sorted(all_tickers)
    print(f"Downloading {len(ticker_list)} tickers...")

    weekly_closes = download_closes(ticker_list, period="2y", interval="1wk")
    daily_closes = download_closes(ticker_list, period="1y", interval="1d")

    output = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "weekly": {},
        "daily": {},
    }

    for b_key, b_ticker in BENCHMARKS.items():
        w_bundle = build_bundle(weekly_closes, b_ticker)
        if w_bundle:
            output["weekly"][b_key] = w_bundle
        d_bundle = build_bundle(daily_closes, b_ticker)
        if d_bundle:
            output["daily"][b_key] = d_bundle

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, separators=(",", ":"))
    print("Saved data.json successfully.")


if __name__ == "__main__":
    main()
