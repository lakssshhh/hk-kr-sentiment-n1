"""Two-stage forecast of the next bar, scored by walk-forward validation.

Stage 1 learns price behaviour from ~2 months of bars. Stage 2 sees only the ~10 days that have
social data and learns what sentiment adds to stage 1's *out-of-sample* errors. Splitting it this
way keeps ten days of text from having to re-learn price dynamics, and isolates the value of text.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .features import PRICE, SENTIMENT

ALPHAS = (10, 100, 1000, 10000)
MODELS = {"random_walk": "Random walk (no change)", "price": "Price only", "full": "Price + sentiment"}


@dataclass
class Ridge:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, alpha: float) -> Ridge:
        mean, scale = x.mean(0), x.std(0)
        scale = np.where(scale > 1e-9, scale, 1.0)
        z, y = (x - mean) / scale, np.clip(y, -4, 4)
        # No intercept: a two-month average drift is noise, not a forecast.
        return cls(mean, scale, np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ y))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.scale) @ self.coef


def fit_price(train: pd.DataFrame) -> Ridge:
    """Ridge on price features, penalty chosen on the last 20% of the training period."""
    train = train.sort_values("end")
    cut = train["end"].quantile(0.8)
    head, tail = train[train["next_end"] <= cut], train[train["end"] > cut]
    best = ALPHAS[-1]
    if len(head) > 50 and len(tail) > 20:
        errs = {a: np.mean((tail["y_std"].clip(-4, 4) - Ridge.fit(head[PRICE].to_numpy(), head["y_std"].to_numpy(), a)
                            .predict(tail[PRICE].to_numpy())) ** 2) for a in ALPHAS}
        best = min(errs, key=errs.get)
    return Ridge.fit(train[PRICE].to_numpy(), train["y_std"].to_numpy(), best)


def labelled(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=[*PRICE, "y_std", "sigma"])


def stage1_walk(df: pd.DataFrame, first_day: pd.Timestamp) -> pd.DataFrame:
    """Out-of-sample price-only predictions, refitted before every UTC day from first_day on."""
    data = labelled(df)
    out = []
    for day, test in data[data["end"] >= first_day].groupby(data["end"].dt.normalize()):
        # A training label must already be known when the first forecast of the day is made.
        train = data[data["next_end"] <= test["end"].min()]
        if len(train) < 150:
            continue
        out.append(test.assign(day=day, z_price=fit_price(train).predict(test[PRICE].to_numpy())))
    return pd.concat(out) if out else data.iloc[0:0].assign(day=pd.NaT, z_price=np.nan)


def stage2_walk(s1: pd.DataFrame, min_days: int, alpha: float) -> pd.DataFrame:
    data = s1.dropna(subset=SENTIMENT)
    days = sorted(data["day"].unique())
    out = []
    for day in days[min_days:]:
        test = data[data["day"] == day]
        train = data[data["next_end"] <= test["end"].min()]
        if train["day"].nunique() < min_days:
            continue
        r = Ridge.fit(train[SENTIMENT].to_numpy(), (train["y_std"] - train["z_price"]).to_numpy(), alpha)
        out.append(test.assign(z_full=test["z_price"] + r.predict(test[SENTIMENT].to_numpy())))
    return pd.concat(out) if out else data.iloc[0:0].assign(z_full=np.nan)


def _hac_t(d: np.ndarray, lags: int = 3) -> tuple[float, float]:
    n = len(d)
    e = d - d.mean()
    var = (e @ e) / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, min(lags, n - 1) + 1))
    if n < 8 or var <= 0:
        return np.nan, np.nan
    t = d.mean() / np.sqrt(var / n)
    return float(t), float(2 * stats.t.sf(abs(t), n - 1))


def evaluate(oos: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Every model scored on the identical set of forecasts."""
    rng, rows = np.random.default_rng(seed), []
    base = oos["y_std"] ** 2
    days = [g.index for _, g in oos.groupby("day")]
    for key, label in MODELS.items():
        z = pd.Series(0.0, oos.index) if key == "random_walk" else oos[f"z_{key}"]
        price_hat = oos["close"] * np.exp(z * oos["sigma"])
        ape = (price_hat - oos["next_close"]).abs() / oos["next_close"]
        loss = (oos["y_std"] - z) ** 2
        row = {"model": key, "label": label, "n": len(oos), "mae_bps": ape.mean() * 1e4,
               "skill": 1 - loss.sum() / base.sum(), "hit": np.nan, "hit_lo": np.nan, "hit_hi": np.nan,
               "dm_t": np.nan, "dm_p": np.nan}
        if key != "random_walk":
            moved = oos["y"] != 0
            hits = (np.sign(z) == np.sign(oos["y"]))[moved].astype(float)
            row["hit"] = hits.mean()
            # Stocks move together, so whole days are resampled rather than single forecasts.
            boot = []
            for _ in range(1000):
                pick = np.concatenate([days[k] for k in rng.integers(0, len(days), len(days))])
                boot.append(hits.reindex(pick).mean())
            row["hit_lo"], row["hit_hi"] = np.nanquantile(boot, [0.025, 0.975])
            # Diebold-Mariano on the loss gap averaged per decision time.
            row["dm_t"], row["dm_p"] = _hac_t((base - loss).groupby(oos["end"]).mean().to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


def permutation_p(s1: pd.DataFrame, oos: pd.DataFrame, m: dict) -> float:
    """How often does sentiment shifted in time do as well as the real thing?

    Each ticker's sentiment block is rotated, which keeps its autocorrelation but breaks its link
    to the next price. The whole of stage 2 is refitted each time.
    """
    data = s1.dropna(subset=SENTIMENT).sort_values(["ticker", "end"])
    gain = ((oos["y_std"] - oos["z_price"]) ** 2 - (oos["y_std"] - oos["z_full"]) ** 2).mean()
    rng, beaten, done = np.random.default_rng(m["seed"]), 0, 0
    for _ in range(m["permutations"]):
        fake = data.copy()
        for _, idx in data.groupby("ticker").groups.items():
            if len(idx) > 4:
                fake.loc[idx, SENTIMENT] = np.roll(data.loc[idx, SENTIMENT].to_numpy(),
                                                   int(rng.integers(2, len(idx) - 1)), axis=0)
        o = stage2_walk(fake, m["min_social_train_days"], m["sentiment_ridge_alpha"])
        g = ((o["y_std"] - o["z_price"]) ** 2 - (o["y_std"] - o["z_full"]) ** 2).mean()
        beaten += g >= gain
        done += 1
    return float((beaten + 1) / (done + 1))


@dataclass
class Result:
    oos: pd.DataFrame
    metrics: pd.DataFrame
    permutation_p: float
    forecasts: pd.DataFrame
    interval_coverage: float
    sentiment_coef: dict


def run(df: pd.DataFrame, cfg) -> Result:
    m = cfg["model"]
    df = df.reset_index(drop=True)
    usable = df.dropna(subset=SENTIMENT)
    first = (usable["end"].min() if len(usable) else df["end"].max()).normalize()
    s1 = stage1_walk(df, first)
    oos = stage2_walk(s1, m["min_social_train_days"], m["sentiment_ridge_alpha"])
    has_oos = len(oos) >= 30
    metrics = evaluate(oos, m["seed"]) if has_oos else pd.DataFrame()
    perm = permutation_p(s1, oos, m) if has_oos else np.nan

    # Live forecast: refit on everything labelled, then predict from each ticker's last bar.
    price_model = fit_price(labelled(df))
    train2 = s1.dropna(subset=SENTIMENT)
    text_model = Ridge.fit(train2[SENTIMENT].to_numpy(), (train2["y_std"] - train2["z_price"]).to_numpy(),
                           m["sentiment_ridge_alpha"]) if len(train2) >= 60 else None
    last = df.sort_values("end").groupby("ticker").tail(1).dropna(subset=[*PRICE, "sigma"]).copy()
    last["z_price"] = price_model.predict(last[PRICE].to_numpy())
    last["uses_sentiment"] = last[SENTIMENT].notna().all(axis=1) & (text_model is not None)
    last["z"] = last["z_price"]
    if last["uses_sentiment"].any():
        u = last["uses_sentiment"]
        last.loc[u, "z"] += text_model.predict(last.loc[u, SENTIMENT].to_numpy())

    resid = (oos["y_std"] - oos["z_full"]) if has_oos else (s1["y_std"] - s1["z_price"])
    tail = (1 - m["interval"]) / 2
    lo, hi = np.quantile(resid, [tail, 1 - tail]) if len(resid) > 20 else stats.norm.ppf([tail, 1 - tail])
    last["pred_return"] = last["z"] * last["sigma"]
    last["pred_price"] = last["close"] * np.exp(last["pred_return"])
    last["pred_low"] = last["close"] * np.exp((last["z"] + lo) * last["sigma"])
    last["pred_high"] = last["close"] * np.exp((last["z"] + hi) * last["sigma"])
    last["p_up"] = [float((resid > -z).mean()) if len(resid) > 20 else float(stats.norm.cdf(z)) for z in last["z"]]
    cost = last["exchange"].map(lambda e: cfg.exchange(e)["cost_bps_roundtrip"] / 1e4)
    last["position"] = np.where(last["pred_return"] > cost, "LONG",
                                np.where(last["pred_return"] < -cost, "SHORT", "FLAT"))
    return Result(oos, metrics, perm, last.reset_index(drop=True), _coverage(oos, m) if has_oos else np.nan,
                  dict(zip(SENTIMENT, text_model.coef, strict=True)) if text_model else {})


def _coverage(oos: pd.DataFrame, m: dict) -> float:
    """Share of outcomes inside an interval built only from residuals known at the time."""
    tail, inside = (1 - m["interval"]) / 2, []
    resid = oos["y_std"] - oos["z_full"]
    for _, day in oos.groupby("day"):
        past = resid[oos["next_end"] <= day["end"].min()]
        if len(past) >= 30:
            lo, hi = np.quantile(past, [tail, 1 - tail])
            r = resid.loc[day.index]
            inside += list((r >= lo) & (r <= hi))
    return float(np.mean(inside)) if inside else np.nan
