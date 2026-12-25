"""A forward test: forecasts are written down before the bar exists and marked afterwards."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KEEP = ["made_at", "exchange", "ticker", "price_time", "price", "target_time", "pred_price", "pred_low",
        "pred_high", "p_up", "position", "uses_sentiment"]
FILL = ["actual", "error_pct", "naive_error_pct", "direction_hit", "inside_range"]
TIMES = ["made_at", "price_time", "target_time"]


def read(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=KEEP + FILL)
    df = pd.read_csv(path)
    for c in TIMES:
        df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
    return df


def append(path: Path, rows: list[dict], made_at: pd.Timestamp) -> pd.DataFrame:
    new = pd.DataFrame([{**r, "made_at": made_at} for r in rows])[KEEP]
    new = new[new["target_time"] > made_at]  # a forecast made after the fact is not a forecast
    old = read(path)
    df = pd.concat([old, new.reindex(columns=KEEP + FILL)], ignore_index=True) if len(old) else \
        new.reindex(columns=KEEP + FILL)
    # The first forecast for a bar stands. Re-running cannot quietly replace it.
    df = df.drop_duplicates(["ticker", "target_time"], keep="first")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def verify(path: Path, bars: pd.DataFrame) -> pd.DataFrame:
    df = read(path)
    if df.empty:
        return df
    actual = {(b.ticker, b.end): b.close for b in bars.itertuples()}
    df["actual"] = [actual.get((r.ticker, r.target_time), r.actual) for r in df.itertuples()]
    df["actual"] = pd.to_numeric(df["actual"])
    done = df["actual"].notna()
    df["error_pct"] = (df["pred_price"] / df["actual"] - 1) * 100
    df["naive_error_pct"] = (df["price"] / df["actual"] - 1) * 100
    hit = np.sign(df["pred_price"] - df["price"]) == np.sign(df["actual"] - df["price"])
    df["direction_hit"] = hit.astype(object).where(done)
    df["inside_range"] = df["actual"].between(df["pred_low"], df["pred_high"]).astype(object).where(done)
    df.to_csv(path, index=False)
    return df
