"""Check only the outstanding first-hour forecasts using exact Yahoo half-hour bars."""
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
import board
from pulse import ledger


def observed(ticker, end):
    stop = int(end.timestamp())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
           f"?period1={stop-3600}&period2={stop}&interval=30m")
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=10) as response:
        item = json.load(response)["chart"]["result"][0]
    if item["meta"]["symbol"] != ticker or item["meta"]["dataGranularity"] != "30m":
        raise ValueError("Unexpected instrument or interval")
    data = dict(zip(item["timestamp"], item["indicators"]["quote"][0]["close"], strict=True))
    price = float(data[stop-1800])
    if not math.isfinite(price) or price <= 0:
        raise ValueError("Invalid close")
    return price


def main():
    base = Path("outputs")
    path = base / "predictions.csv"
    book = ledger.read(path)
    waiting = book[book.actual.isna()]
    rows = []
    for r in waiting.itertuples():
        if r.target_time + pd.Timedelta(minutes=20) > pd.Timestamp.now(tz="UTC"):
            continue
        try:
            rows.append((r.ticker, r.target_time, observed(r.ticker, r.target_time)))
        except (OSError, TypeError, ValueError, IndexError, KeyError) as exc:
            print(r.ticker, exc)
    if rows:
        ledger.verify(path, pd.DataFrame(rows, columns=["ticker", "end", "close"]))
    for folder in [base, base / "replay"]:
        if (folder / "tickers.csv").exists():
            if folder != base:
                (folder / "predictions.csv").write_bytes(path.read_bytes())
            board.out = folder
            board.build()
    remaining = ledger.read(path).actual.isna().sum()
    if remaining:
        raise SystemExit(f"{remaining} still awaiting observed prices")


if __name__ == "__main__":
    main()
