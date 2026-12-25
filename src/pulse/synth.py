"""Synthetic data for the demo and the tests. Invented tickers, prices and posts.

`edge` sets how strongly crowd mood moves the next bar: 0 means there is nothing to find.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .config import Asset, Config
from .prices import grid
from .schema import tidy, to_frame

TEXT = {
    "HKEX": {1: ["睇好，買入咗", "今日反彈，加倉", "業績好過預期，睇升", "目標 {up}，揸住", "回購利好"],
             0: ["有冇人知幾時派息", "今日成交幾多", "等開市先算"],
             -1: ["又跌，止蝕算數", "睇淡，沽清", "大跌，支持 {dn} 守唔守到", "坐艇，仲要弱勢"]},
    "KRX": {1: ["호재 떴다 매수했음", "반등 간다 목표가 {up}", "실적 기대, 존버", "저점이다 추매"],
            0: ["배당 언제 나오나요", "오늘 거래량 얼마", "공시 확인하세요"],
            -1: ["또 하락 손절했다", "악재다 매도", "급락하네 지지 {dn} 깨지나", "물렸다 답답"]},
}


def _tag(k: int) -> str:
    """Letters that make each invented post unique, so spam removal does not swallow the demo."""
    return "".join(chr(97 + (k // 26**i) % 26) for i in range(3))


def demo_config(cfg: Config) -> Config:
    raw = copy.deepcopy(cfg.raw)
    assets = []
    for ex in raw["exchanges"]:
        assets += [Asset(ex, f"DEMO-{ex[:2]}{i}", f"Demo {ex} {i}", str(i)) for i in range(1, 6)]
    return Config(raw, cfg.root, assets)


def make(cfg: Config, now: pd.Timestamp, edge: float = 0.0, seed: int = 0, posts_per_day: float = 60):
    rng = np.random.default_rng(seed)
    start = now - pd.Timedelta(days=cfg["window_days"])
    bars, rows, coverage = [], [], []
    for ex, spec in cfg["exchanges"].items():
        g = grid(spec["calendar"], now - pd.Timedelta(days=61), now + pd.Timedelta(days=15), cfg["bar_minutes"])
        g_past = g[g["end"] + pd.Timedelta(minutes=cfg["price_delay_minutes"]) <= now].reset_index(drop=True)
        n = len(g_past)
        market = rng.normal(size=n)
        for a in cfg.by_exchange(ex):
            mood = np.zeros(n)
            for i in range(1, n):
                mood[i] = 0.85 * mood[i - 1] + np.sqrt(1 - 0.85**2) * rng.normal()
            night = g_past["overnight"].shift(1, fill_value=False).to_numpy()
            sigma = np.where(night, 0.011, 0.005 * np.sqrt(g_past["hours"]))
            shock = 0.5 * market + np.sqrt(0.75) * rng.standard_t(5, n) / np.sqrt(5 / 3)
            ret = sigma * (shock + edge * np.r_[0, mood[:-1]])  # mood known at bar i-1 moves bar i
            close = (rng.uniform(40, 500) if ex == "HKEX" else rng.uniform(5e4, 3e5)) * np.exp(np.cumsum(ret))
            open_ = np.r_[close[0], close[:-1]] * np.exp(np.where(night, ret * 0.7, 0))
            wick = np.abs(rng.normal(0, 0.0015, (2, n)))
            bars.append(g_past.assign(open=open_, close=close, ticker=a.ticker, exchange=ex,
                                      high=np.maximum(open_, close) * (1 + wick[0]),
                                      low=np.minimum(open_, close) * (1 - wick[1]),
                                      volume=rng.lognormal(13, 0.4, n)))
            ends, levels = g_past["end"], (close[-1] * 1.05, close[-1] * 0.95)
            fmt = {"up": f"{levels[0]:.0f}", "dn": f"{levels[1]:.0f}"}
            popularity = rng.uniform(0.4, 1.6)
            for source in spec["sources"]:
                coverage.append({"ticker": a.ticker, "source": source, "start": start})
                count = rng.poisson(posts_per_day * cfg["window_days"] * popularity * (0.8 if source != "telegram" else 0.2))
                for k in range(count):
                    ts = start + (now - start) * rng.random()
                    i = max(int(ends.searchsorted(ts, side="right")), 0)  # mood of the bar being traded
                    m = mood[min(i, n - 1)] * 0.9 + rng.normal(0, 0.8)
                    side = 1 if m > 0.6 else -1 if m < -0.6 else 0
                    rows.append({
                        "id": f"{source}{a.ticker}{k}", "kind": "social", "source": source, "exchange": ex,
                        "ticker": a.ticker, "ts": ts.isoformat(), "text": f"{rng.choice(TEXT[ex][side]).format(**fmt)} ~{_tag(k)}",
                        "author": f"u{rng.integers(400)}", "likes": int(rng.poisson(2)), "views": int(rng.poisson(90)),
                        "author_followers": 12000 if source == "telegram" else None,
                        "verified_holder": bool(rng.random() < 0.5) if source == "naver" else None})
            for k in range(rng.integers(4, 12)):
                ts = start + (now - start) * rng.random()
                word = rng.choice(["beats forecasts, shares rise", "faces weaker demand", "announces new product"])
                rows.append({"id": f"news{a.ticker}{k}", "kind": "news", "source": "exa", "exchange": ex,
                             "ticker": a.ticker, "ts": ts.isoformat(), "text": f"{a.name} {word} ({k})"})
    cov = pd.DataFrame(coverage)
    cov["start"] = pd.to_datetime(cov["start"], utc=True).astype("datetime64[ns, UTC]")
    return pd.concat(bars, ignore_index=True), tidy(to_frame(rows), start, now, cfg["latency_minutes"]), cov
