import json
import os
import urllib.parse
from datetime import datetime
import numpy as np
import pandas as pd
import requests
import yfinance as yf

BENCHMARKS = {
    "NIFTY50": "^NSEI",
    "NIFTY500": "^CRSLDX",
}

SECTORS = {
    "Nifty Bank": {"yf": "^NSEBANK", "tv": "NSE:BANKNIFTY"},
    "Nifty IT": {"yf": "^CNXIT", "tv": "NSE:CNXIT"},
    "Nifty Auto": {"yf": "^CNXAUTO", "tv": "NSE:CNXAUTO"},
    "Nifty Pharma": {"yf": "^CNXPHARMA", "tv": "NSE:CNXPHARMA"},
    "Nifty FMCG": {"yf": "^CNXFMCG", "tv": "NSE:CNXFMCG"},
    "Nifty Metal": {"yf": "^CNXMETAL", "tv": "NSE:CNXMETAL"},
    "Nifty Realty": {"yf": "^CNXREALTY", "tv": "NSE:CNXREALTY"},
    "Nifty Energy": {"yf": "^CNXENERGY", "tv": "NSE:CNXENERGY"},
    "Nifty Infra": {"yf": "^CNXINFRA", "tv": "NSE:CNXINFRA"},
    "Nifty PSU Bank": {"yf": "^CNXPSUBANK", "tv": "NSE:CNXPSUBANK"},
    "Nifty Fin Service": {"yf": "NIFTY_FIN_SERVICE.NS", "tv": "NSE:CNXFINANCE"},
}

# Top constituent stocks for Sector-to-Stock Drill-Down
SECTOR_CONSTITUENTS = {
    "Nifty Bank": ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK"],
    "Nifty IT": ["TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM"],
    "Nifty Auto": ["M&M", "MARUTI", "TATAMOTORS", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO"],
    "Nifty Pharma": ["SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "AUROPHARMA"],
    "Nifty FMCG": ["ITC", "HINDUNILVR", "NESTLEIND", "BRITANNIA", "TATACONSUM", "GODREJCP"],
    "Nifty Metal": ["TATASTEEL", "HINDALCO", "JSWSTEEL", "VEDL", "JINDALSTEL", "NMDC"],
    "Nifty Realty": ["DLF", "MACROTECH", "GODREJPROP", "OBEROIRLTY", "PHOENIXLTD"],
    "Nifty Energy": ["RELIANCE", "NTPC", "ONGC", "POWERGRID", "BPCL", "TATAPOWER"],
    "Nifty Infra": ["LT", "BHARTIARTL", "ULTRACEMCO", "GRASIM", "ADANIPORTS", "SIEMENS"],
    "Nifty PSU Bank": ["SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "INDIANB"],
    "Nifty Fin Service": ["HDFCBANK", "ICICIBANK", "BAJFINANCE", "BAJAJFINSV", "JIOFIN", "PFC"],
}

# Custom Watchlist (edit this list anytime)
WATCHLIST = [
    "RELIANCE", "HDFCBANK", "TCS", "INFY", "ICICIBANK", "SBIN",
    "LT", "TATAMOTORS", "SUNPHARMA", "BAJFINANCE", "ITC", "M&M"
]

def get_quadrant(x: float, y: float) -> str:
    if x >= 100 and y >= 100:
        return "Accelerating"
    if x >= 100 and y < 100:
        return "Decelerating"
    if x < 100 and y < 100:
        return "Underperforming"
    return "Recovering"

def calculate_rrg(asset_close: pd.Series, bench_close: pd.Series, window: int = 10):
    df = pd.DataFrame({"asset": asset_close, "bench": bench_close}).dropna()
    if len(df) < window * 2:
        return []

    rs = 100.0 * (df["asset"] / df["bench"])
    rs_mean = rs.rolling(window=window).mean()
    rs_std = rs.rolling(window=window).std(ddof=0).replace(0, np.nan)
    rs_ratio = 100.0 + ((rs - rs_mean) / rs_std)

    roc = rs_ratio.pct_change() * 100.0
    roc_mean = roc.rolling(window=window).mean()
    roc_std = roc.rolling(window=window).std(ddof=0).replace(0, np.nan)
    rs_momentum = 100.0 + ((roc - roc_mean) / roc_std)

    # Velocity / Rotation Speed (Euclidean distance from previous point)
    dx = rs_ratio.diff()
    dy = rs_momentum.diff()
    speed = np.hypot(dx, dy).fillna(0.0)

    out = pd.DataFrame({
        "date": df.index.strftime("%Y-%m-%d"),
        "x": rs_ratio.round(2),
        "y": rs_momentum.round(2),
        "speed": speed.round(2),
    }).dropna()

    return out.to_dict(orient="records")

def send_whatsapp_alert(message: str):
    phone = os.getenv("WHATSAPP_PHONE")
    api_key = os.getenv("WHATSAPP_API_KEY")
    if not phone or not api_key:
        print("WhatsApp secrets not set; skipping notification.")
        return

    encoded = urllib.parse.quote(message)
    url = f"https://api.callmebot.com/whatsapp.php?phone={phone}&text={encoded}&apikey={api_key}"
    try:
        resp = requests.get(url, timeout=15)
        print(f"WhatsApp alert status: {resp.status_code}")
    except Exception as e:
        print(f"WhatsApp alert failed: {e}")

def build_dataset(interval: str, period: str):
    stock_set = set(WATCHLIST)
    for stocks in SECTOR_CONSTITUENTS.values():
        stock_set.update(stocks)

    yf_tickers = (
        list(BENCHMARKS.values())
        + [v["yf"] for v in SECTORS.values()]
        + [f"{s}.NS" for s in stock_set]
    )

    raw = yf.download(list(set(yf_tickers)), period=period, interval=interval, auto_adjust=True, progress=False)
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw

    result = {}
    for bench_key, bench_ticker in BENCHMARKS.items():
        if bench_ticker not in closes.columns:
            continue

        bench_series = closes[bench_ticker].dropna()
        if bench_series.empty:
            continue

        sectors_out = {}
        for name, meta in SECTORS.items():
            if meta["yf"] in closes.columns:
                pts = calculate_rrg(closes[meta["yf"]], bench_series)
                if pts:
                    sectors_out[name] = {"tv": meta["tv"], "points": pts}

        watchlist_out = {}
        for sym in WATCHLIST:
            t = f"{sym}.NS"
            if t in closes.columns:
                pts = calculate_rrg(closes[t], bench_series)
                if pts:
                    watchlist_out[sym] = {"tv": f"NSE:{sym}", "points": pts}

        constituents_out = {}
        for sec_name, syms in SECTOR_CONSTITUENTS.items():
            sec_stocks = {}
            for sym in syms:
                t = f"{sym}.NS"
                if t in closes.columns:
                    pts = calculate_rrg(closes[t], bench_series)
                    if pts:
                        sec_stocks[sym] = {"tv": f"NSE:{sym}", "points": pts}
            if sec_stocks:
                constituents_out[sec_name] = sec_stocks

        result[bench_key] = {
            "benchmark": [
                {"date": d.strftime("%Y-%m-%d"), "close": round(float(v), 2)}
                for d, v in bench_series.items()
            ],
            "sectors": sectors_out,
            "watchlist": watchlist_out,
            "constituents": constituents_out,
        }
    return result

def check_crossovers_and_notify(daily_data):
    nifty50 = daily_data.get("NIFTY50", {}).get("sectors", {})
    alerts = []
    for name, info in nifty50.items():
        pts = info["points"]
        if len(pts) < 2:
            continue
        prev_q = get_quadrant(pts[-2]["x"], pts[-2]["y"])
        curr_q = get_quadrant(pts[-1]["x"], pts[-1]["y"])
        if prev_q != curr_q and curr_q in ("Recovering", "Accelerating"):
            alerts.append(f"• {name}: {prev_q} → {curr_q} (Speed: {pts[-1]['speed']})")

    if alerts:
        msg = "Nifty RRG Daily Crossover Alert:\n" + "\n".join(alerts)
        send_whatsapp_alert(msg)

def main():
    weekly = build_dataset(interval="1wk", period="2y")
    daily = build_dataset(interval="1d", period="1y")

    payload = {
        "updated_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "weekly": weekly,
        "daily": daily,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print("Successfully updated data.json")

    check_crossovers_and_notify(daily)

if __name__ == "__main__":
    main()
