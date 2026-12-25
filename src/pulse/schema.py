"""The one table every source is normalised to."""
from __future__ import annotations

import hashlib
import html
import re

import pandas as pd

COLUMNS = [
    "id", "kind", "source", "exchange", "ticker", "ts", "available_at", "text", "author",
    "author_followers", "likes", "dislikes", "reposts", "views", "replies", "verified_holder", "url",
]
NUMERIC = ["author_followers", "likes", "dislikes", "reposts", "views", "replies"]


def clean_text(*parts: str | None) -> str:
    text = html.unescape(" ".join(p for p in parts if p))
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def anonymise(author: str | None) -> str | None:
    """Authors are only needed for de-duplication, so names never reach disk."""
    return hashlib.sha256(author.encode()).hexdigest()[:12] if author else None


def to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    for col in ("ts", "available_at"):
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce", format="ISO8601").astype("datetime64[ns, UTC]")
    for col in NUMERIC:
        # A field the source does not expose stays missing. It is never filled with 0.
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def tidy(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, latency_minutes: float) -> pd.DataFrame:
    """Drop undated, empty, out-of-window and copy-pasted rows, and set available_at."""
    df = df[df["ts"].notna() & (df["ts"] >= start) & (df["ts"] <= end)].copy()
    df = df[df["text"].str.len() >= 2]
    default = df["ts"] + pd.Timedelta(minutes=latency_minutes)
    df["available_at"] = df["available_at"].fillna(default)
    df = df.sort_values("ts")
    df = df.drop_duplicates(["source", "id", "ticker"])
    # Spam: identical long text on the same ticker. The first appearance is kept.
    key = df["text"].str.lower().str.replace(r"\W+", "", regex=True)
    copies = key.where(key.str.len() >= 12, df["source"] + df["id"].astype(str))
    return df[~pd.DataFrame({"t": df["ticker"], "k": copies}).duplicated()].reset_index(drop=True)
