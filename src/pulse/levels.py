"""Support and resistance from price action, plus the price levels the crowd itself is quoting."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def chart_levels(bars: pd.DataFrame, keep: int = 2) -> dict:
    """Clusters swing highs/lows; strength = touches weighted by recency and volume."""
    b = bars.sort_values("end").reset_index(drop=True)
    price = float(b["close"].iloc[-1])
    daily = b.groupby("session").agg(high=("high", "max"), low=("low", "min"))
    atr = float((daily["high"] - daily["low"]).tail(14).mean())
    k, points = 3, []
    vol = b["volume"] / max(b["volume"].mean(), 1e-9)
    for i in range(k, len(b) - k):
        w = b.iloc[i - k: i + k + 1]
        weight = 0.5 ** ((len(b) - i) / 120) * (0.5 + min(vol[i], 3) / 2)
        if b["high"][i] == w["high"].max():
            points.append((b["high"][i], weight))
        if b["low"][i] == w["low"].min():
            points.append((b["low"][i], weight))
    clusters: list[list[tuple[float, float]]] = []
    for p in sorted(points):
        if clusters and p[0] - np.mean([q[0] for q in clusters[-1]]) <= 0.35 * atr:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    scored = [(float(np.average([p for p, _ in c], weights=[w for _, w in c])), float(sum(w for _, w in c)), len(c))
              for c in clusters]
    gap = 0.15 * atr
    near = lambda side: sorted(  # strongest within three daily ranges, then nearest first
        sorted((s for s in scored if side(s[0]) and abs(s[0] - price) <= 3 * atr), key=lambda s: -s[1])[:keep],
        key=lambda s: abs(s[0] - price))
    pack = lambda xs: [{"price": p, "touches": n, "basis": "swing"} for p, _, n in xs]
    support, resistance = pack(near(lambda p: p < price - gap)), pack(near(lambda p: p > price + gap))
    # At a fresh extreme there is no history on one side, so a volatility projection is labelled as such.
    support = support or [{"price": price - atr, "touches": 0, "basis": "1 ATR"}]
    resistance = resistance or [{"price": price + atr, "touches": 0, "basis": "1 ATR"}]
    return {"support": support, "resistance": resistance, "atr": atr}


CONTEXT = re.compile(r"支持|守|阻力|目標|目标|見|睇|上望|下望|破|止蝕|지지|저항|목표|손절|매수가|평단|간다|가자|"
                     r"support|resist|target|stop", re.I)
KOREAN = re.compile(r"(\d+(?:\.\d+)?)만\s?(?:(\d)천)?")
PLAIN = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\d,]|\.\d|\s?[%％億亿萬万만억년월일倍배])")


def quoted_prices(text: str, price: float, band: float = 0.25) -> list[float]:
    """Numbers near a level word that are plausible prices for this stock."""
    found = []
    for m in KOREAN.finditer(text):
        found.append((m.start(), m.end(), float(m[1]) * 1e4 + (int(m[2]) * 1e3 if m[2] else 0)))
    for m in PLAIN.finditer(text):
        found.append((m.start(), m.end(), float(m[1].replace(",", ""))))
    return [v for a, b, v in found
            if abs(v / price - 1) <= band and CONTEXT.search(text[max(0, a - 12): b + 8])]


def crowd_levels(posts: pd.DataFrame, price: float, top: int = 2) -> list[dict]:
    """Levels quoted by at least two different authors, rounded to 1% buckets."""
    votes: dict[int, set] = {}
    values: dict[int, list] = {}
    for p in posts.itertuples():
        for v in quoted_prices(p.text, price):
            key = round(np.log(v / price) / 0.01)
            votes.setdefault(key, set()).add(p.author or p.id)
            values.setdefault(key, []).append(v)
    ranked = sorted((k for k in votes if len(votes[k]) >= 2), key=lambda k: -len(votes[k]))[:top]
    return [{"price": float(np.median(values[k])), "authors": len(votes[k])} for k in ranked]
