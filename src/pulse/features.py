"""Point-in-time features.

One rule: a row decided at bar end T uses prices up to T and text with available_at <= T.
Likes and views are excluded from the model because they are read at scrape time, which means
they contain information from after T. They are used in the report only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE = ["r1", "r_day", "stretch", "r1_x_night", "market_r1"]
SENTIMENT = ["social", "social_shift", "attention", "news"]


def _hours(s) -> np.ndarray:
    return pd.DatetimeIndex(s).tz_convert(None).to_numpy("datetime64[s]").astype("int64") / 3600.0


def price_features(bars: pd.DataFrame, bars_per_day: int = 7) -> pd.DataFrame:
    out = []
    for _, b in bars.sort_values("end").groupby("ticker", sort=False):
        b = b.reset_index(drop=True)
        logp = np.log(b["close"])
        ret = logp.diff()
        night = b["session"].ne(b["session"].shift()) & b.index.to_series().gt(0)
        # Volatility per sqrt(hour) for intraday bars; its own scale for the overnight step.
        day_var = (ret**2 / b["hours"]).where(~night).ewm(halflife=40, min_periods=15).mean().ffill()
        night_var = (ret**2).where(night).ewm(halflife=10, min_periods=5).mean().ffill()
        sig_next = np.sqrt(np.where(b["overnight"], night_var, day_var * b["next_hours"]))
        sig_now = np.sqrt(np.where(night, night_var, day_var * b["hours"]))
        sig_day = np.sqrt(day_var * b["hours"].rolling(bars_per_day).sum() + night_var)
        b["sigma"] = sig_next
        b["r1"] = (ret / sig_now).clip(-5, 5)
        b["r_day"] = ((logp - logp.shift(bars_per_day)) / sig_day).clip(-5, 5)
        b["stretch"] = ((logp - logp.rolling(5 * bars_per_day).mean()) / sig_day).clip(-5, 5)
        b["r1_x_night"] = b["r1"] * b["overnight"]
        # The label must be the very next scheduled bar. After a halt there is no label.
        follows = b["end"].shift(-1) == b["next_end"]
        b["y"] = (logp.shift(-1) - logp).where(follows)
        b["y_std"] = b["y"] / b["sigma"]
        b["next_close"] = b["close"].shift(-1).where(follows)
        out.append(b)
    df = pd.concat(out, ignore_index=True)
    df["market_r1"] = df.groupby(["exchange", "end"])["r1"].transform("mean")
    return df


def _decayed(t: float, when: np.ndarray, value: np.ndarray, half_life: float, lookback: float):
    age = t - when
    use = (age >= 0) & (age <= lookback)
    w = np.exp2(-age[use] / half_life)
    return float((w * value[use]).sum()), float(w.sum()), int(use.sum())


def sentiment_features(frame: pd.DataFrame, posts: pd.DataFrame, coverage: pd.DataFrame, m: dict) -> pd.DataFrame:
    """Adds SENTIMENT columns. Rows no social source fully covers stay NaN instead of 'no chatter'."""
    df = frame.copy()
    for c in SENTIMENT:
        df[c] = np.nan
    df["posts_in_view"] = 0
    df["social_sources"] = ""
    df["news_in_view"] = 0
    look, half = m["social_lookback_h"], m["social_half_life_h"]
    for ticker, idx in df.groupby("ticker").groups.items():
        rows = df.loc[idx].sort_values("end")
        cov = coverage[coverage["ticker"] == ticker]
        mine = posts[posts["ticker"] == ticker]
        news = mine[mine["kind"] == "news"]
        nt, nv = _hours(news["available_at"]), news["sentiment"].to_numpy(float)
        streams = {}
        for c in cov.itertuples():
            s = mine[(mine["kind"] == "social") & (mine["source"] == c.source)]
            streams[c.source] = (_hours([c.start])[0], _hours(s["available_at"]), s["sentiment"].to_numpy(float))
        # Partial LIHKG searches contribute observed posts only. They cannot
        # qualify a bar for evaluation or establish a volume baseline.
        partial = mine[(mine["kind"] == "social") & (mine["source"] == "lihkg")]
        history: dict[str, list[float]] = {k: [] for k in streams}
        for i, t in zip(rows.index, _hours(rows["end"]), strict=True):
            ready = {k: v for k, v in streams.items() if t - look >= v[0]}
            if not ready:
                continue
            slow_s = slow_w = fast_s = fast_w = 0.0
            seen, spikes = 0, []
            active = []
            for k, (_, when, val) in ready.items():
                a, b, n = _decayed(t, when, val, half, look)
                if n:
                    active.append(k)
                c, d, _ = _decayed(t, when, val, half / 4, look)
                slow_s, slow_w, fast_s, fast_w, seen = slow_s + a, slow_w + b, fast_s + c, fast_w + d, seen + n
                past, level = history[k], np.log1p(n)
                if len(past) >= 5:  # compared with this ticker's own past on this source only
                    spikes.append((level - np.mean(past)) / max(np.std(past), 0.25))
                past.append(level)
            if "lihkg" not in streams and len(partial):
                when = _hours(partial["available_at"])
                val = partial["sentiment"].to_numpy(float)
                a, b, n = _decayed(t, when, val, half, look)
                if n:
                    active.append("lihkg")
                    c, d, _ = _decayed(t, when, val, half / 4, look)
                    slow_s += a
                    slow_w += b
                    fast_s += c
                    fast_w += d
                    seen += n
            # Shrink to zero when few posts are in view: two loud posts are not a consensus.
            slow, fast = slow_s / (slow_w + 3), fast_s / (fast_w + 3)
            ns, nw, news_count = _decayed(t, nt, nv, m["news_half_life_h"], m["news_lookback_h"])
            df.loc[i, SENTIMENT] = [slow, fast - slow, float(np.clip(np.mean(spikes), -3, 3)) if spikes else 0.0,
                                    ns / (nw + 1)]
            df.loc[i, "posts_in_view"] = seen
            df.loc[i, "social_sources"] = "|".join(sorted(active))
            df.loc[i, "news_in_view"] = news_count
    return df
