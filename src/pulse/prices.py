"""Exchange-aware price bars.

Yahoo's own hourly grid is awkward around the Hong Kong lunch break, so 30-minute bars are
downloaded and resampled onto a grid built from the official exchange calendar.
"""
from __future__ import annotations

import exchange_calendars as xcals
import pandas as pd

UTC_NS = "datetime64[ns, UTC]"


def grid(calendar: str, start: pd.Timestamp, end: pd.Timestamp, minutes: int) -> pd.DataFrame:
    """All bar intervals [start, end) including holidays, half days, lunch and late opens."""
    cal = xcals.get_calendar(calendar)
    sched = cal.schedule.loc[start.tz_convert(None).normalize(): end.tz_convert(None).normalize()]
    step, rows = pd.Timedelta(minutes=minutes), []
    for day, s in sched.iterrows():
        has_break = pd.notna(s["break_start"]) and s["break_start"] < s["close"]
        parts = [(s["open"], s["break_start"]), (s["break_end"], s["close"])] if has_break \
            else [(s["open"], s["close"])]
        for lo, hi in parts:
            while lo < hi:
                rows.append((day, lo, min(lo + step, hi)))
                lo += step
    g = pd.DataFrame(rows, columns=["session", "start", "end"])
    for c in ("start", "end"):
        g[c] = pd.to_datetime(g[c], utc=True).astype(UTC_NS)
    g["next_end"] = g["end"].shift(-1)
    g["hours"] = (g["end"] - g["start"]).dt.total_seconds() / 3600
    g["next_hours"] = g["hours"].shift(-1)
    g["overnight"] = (g["session"].shift(-1) != g["session"]) & g["next_end"].notna()
    return g


def to_bars(raw: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """Resample raw OHLCV (UTC index = bar start) onto the grid.

    Prints stamped at or after the close belong to the closing auction and join the last bar.
    """
    raw = raw.dropna(subset=["close"]).sort_index()
    left = pd.DataFrame({"t": pd.DatetimeIndex(raw.index).astype(UTC_NS)}).assign(
        **{c: raw[c].to_numpy() for c in ("open", "high", "low", "close", "volume")})
    m = pd.merge_asof(left, g[["session", "start", "end"]], left_on="t", right_on="start")
    m = m[m["start"].notna() & (m["t"] < m["end"] + pd.Timedelta(minutes=30))]
    bars = m.groupby("start").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                  close=("close", "last"), volume=("volume", "sum")).reset_index()
    return bars.merge(g, on="start", how="left")


def add_closing_bar(raw: pd.DataFrame, daily: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """Rebuild a missing last bar from the official daily bar.

    Yahoo's intraday feed for the KRX stops at 15:00, but the session and its closing auction run to
    15:30. Without this, n+1 after 14:00 is a bar that never arrives and no overnight move has a label.
    """
    rows = {}
    for session, bars in g.groupby("session"):
        first, last = bars.iloc[0], bars.iloc[-1]
        today = raw[(raw.index >= first["start"]) & (raw.index < last["end"] + pd.Timedelta(minutes=30))]
        if today.empty or session not in daily.index or pd.isna(daily.at[session, "close"]):
            continue
        # Skip days the intraday download only partly covers, and days whose last bar is present.
        if today.index[0] >= first["end"] or today.index[-1] >= last["start"]:
            continue
        d, open_ = daily.loc[session], today["close"].iloc[-1]
        # A daily extreme beyond everything seen intraday must have happened in the missing part.
        high = d["high"] if d["high"] > today["high"].max() else max(open_, d["close"])
        low = d["low"] if d["low"] < today["low"].min() else min(open_, d["close"])
        rows[last["start"]] = {"open": open_, "high": high, "low": low, "close": d["close"],
                               "volume": max(d["volume"] - today["volume"].sum(), 0)}
    if not rows:
        return raw
    return pd.concat([raw, pd.DataFrame.from_dict(rows, orient="index")]).sort_index()


def download(ticker: str, days: int, interval: str = "30m") -> pd.DataFrame:
    import yfinance as yf
    yf.set_tz_cache_location("data/yahoo")

    # Unadjusted for dividends, so that daily closes and intraday prices are on the same scale.
    df = yf.download(ticker, period=f"{days}d", interval=interval, auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"Yahoo returned no prices for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    if interval == "1d":
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
        return df[["open", "high", "low", "close", "volume"]]
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return df[["open", "high", "low", "close", "volume"]]


def collect(cfg, now: pd.Timestamp, fetch=download) -> pd.DataFrame:
    frames = []
    for ex, spec in cfg["exchanges"].items():
        g = grid(spec["calendar"], now - pd.Timedelta(days=cfg["price_history_days"] + 3),
                 now + pd.Timedelta(days=15), cfg["bar_minutes"])
        for asset in cfg.by_exchange(ex):
            raw = fetch(asset.ticker, cfg["price_history_days"])
            raw = add_closing_bar(raw, fetch(asset.ticker, cfg["price_history_days"], "1d"), g)
            bars = to_bars(raw, g)
            bars = bars[bars["end"] + pd.Timedelta(minutes=cfg["price_delay_minutes"]) <= now]
            frames.append(bars.assign(ticker=asset.ticker, exchange=ex))
    return pd.concat(frames, ignore_index=True)
