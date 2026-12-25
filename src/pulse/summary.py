"""One row per ticker: everything the report ranks and draws."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .levels import chart_levels, crowd_levels


def engagement_weight(p: pd.DataFrame) -> pd.Series:
    """Report-only weight: 1 + log(engagement), scaled by audience where the source exposes it."""
    reach = p["likes"].fillna(0) * 5 + p["replies"].fillna(0) * 3 + p["reposts"].fillna(0) * 5 + p["views"].fillna(0) / 100
    return 1 + np.log1p(reach.clip(lower=0)) + np.log10(p["author_followers"].fillna(0) + 1) / 4


def _mood(p: pd.DataFrame) -> float:
    if p.empty:
        return np.nan
    w = engagement_weight(p)
    return float((w * p["sentiment"]).sum() / w.sum())


def build(cfg, bars: pd.DataFrame, posts: pd.DataFrame, forecasts: pd.DataFrame, now: pd.Timestamp) -> list[dict]:
    rows = []
    fc = forecasts.set_index("ticker")
    for a in cfg.assets:
        b = bars[bars["ticker"] == a.ticker].sort_values("end")
        if b.empty or a.ticker not in fc.index:
            continue
        f, p = fc.loc[a.ticker], posts[posts["ticker"] == a.ticker]
        social, news = p[p["kind"] == "social"], p[p["kind"] == "news"]
        price = float(b["close"].iloc[-1])
        longs, shorts = int((social["stance"] == "long").sum()), int((social["stance"] == "short").sum())
        mood = _mood(social)
        week = b[b["end"] >= now - pd.Timedelta(days=cfg["window_days"])]
        move = float(price / week["close"].iloc[0] - 1) if len(week) else np.nan
        holders = social[social["verified_holder"] == True]  # noqa: E712 - column is object with missing values
        others = social[social["verified_holder"] == False]  # noqa: E712
        flags = []
        if len(social) >= 10 and abs(mood) > 0.1 and abs(move) > 0.02 and np.sign(mood) != np.sign(move):
            flags.append("Crowd bullish while price falls" if mood > 0 else "Crowd bearish while price rises")
        if len(holders) >= 10 and len(others) >= 10:
            gap = holders["sentiment"].mean() - others["sentiment"].mean()
            if abs(gap) > 0.15:
                flags.append(f"Verified holders are {'more' if gap > 0 else 'less'} bullish than non-holders")
        if len(news) >= 3 and len(social) >= 10:
            nm = news["sentiment"].mean()
            if abs(nm) > 0.1 and abs(mood) > 0.1 and np.sign(nm) != np.sign(mood):
                flags.append("News and crowd disagree")
        ranked = social.assign(w=engagement_weight(social) * social["sentiment"]).sort_values("w") if len(social) else social
        rows.append({
            "exchange": a.exchange, "ticker": a.ticker, "name": a.name, "currency": cfg.exchange(a.exchange)["currency"],
            "price": price, "price_time": b["end"].iloc[-1], "window_move": move,
            "mentions": len(social), "news_count": len(news), "sources": social["source"].value_counts().to_dict(),
            "sentiment": mood, "news_sentiment": float(news["sentiment"].mean()) if len(news) else np.nan,
            "crowd_long": longs, "crowd_short": shorts,
            "crowd_position": "none stated" if longs + shorts < 3 else
            "net long" if longs > 1.25 * shorts else "net short" if shorts > 1.25 * longs else "split",
            "position": f["position"], "p_up": float(f["p_up"]), "pred_return": float(f["pred_return"]),
            "direction": "up" if f["pred_return"] > 0 else "down" if f["pred_return"] < 0 else "flat",
            "pred_price": float(f["pred_price"]), "pred_low": float(f["pred_low"]), "pred_high": float(f["pred_high"]),
            "target_time": f["next_end"], "uses_sentiment": bool(f["uses_sentiment"]),
            **chart_levels(b), "crowd_levels": crowd_levels(social, price), "flags": flags,
            "bullish_post": ranked["text"].iloc[-1][:160] if len(ranked) and ranked["w"].iloc[-1] > 0 else None,
            "bearish_post": ranked["text"].iloc[0][:160] if len(ranked) and ranked["w"].iloc[0] < 0 else None,
        })
    return rows
