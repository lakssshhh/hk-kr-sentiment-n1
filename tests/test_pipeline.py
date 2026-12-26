import json

import numpy as np
import pandas as pd
import pytest
from conftest import NOW

from pulse import cli, features, ledger, levels, model, prices, sentiment, sources, synth


def day(cal, d, minutes=60):
    t = pd.Timestamp(d, tz="UTC")
    g = prices.grid(cal, t, t, minutes)
    return g[g["session"] == pd.Timestamp(d)]


def test_grid_lunch_break_half_day_and_holiday():
    normal = day("XHKG", "2026-12-23")
    assert list(normal["hours"]) == [1, 1, 0.5, 1, 1, 1]
    assert day("XHKG", "2026-12-24")["end"].max() == pd.Timestamp("2026-12-24 04:00", tz="UTC")
    assert day("XKRX", "2026-12-25").empty
    g = prices.grid("XKRX", pd.Timestamp("2026-12-24", tz="UTC"), pd.Timestamp("2026-12-28", tz="UTC"), 60)
    last = g[g["session"] == pd.Timestamp("2026-12-24")].iloc[-1]
    assert last["overnight"] and last["next_end"] == pd.Timestamp("2026-12-28 01:00", tz="UTC")


def test_closing_auction_joins_last_bar():
    g = day("XHKG", "2026-12-23")
    idx = pd.DatetimeIndex(["2026-12-23 07:00", "2026-12-23 07:30", "2026-12-23 08:00"], tz="UTC")
    raw = pd.DataFrame({"open": [1, 2, 3], "high": [1, 2, 3], "low": [1, 2, 3], "close": [1.0, 2, 3], "volume": 1}, idx)
    bars = prices.to_bars(raw, g)
    assert len(bars) == 1 and bars["close"][0] == 3 and bars["volume"][0] == 3


def test_missing_krx_close_is_rebuilt_from_the_daily_bar():
    g = day("XKRX", "2026-12-23")
    idx = pd.date_range("2026-12-23 00:00", "2026-12-23 05:30", freq="30min", tz="UTC")  # Yahoo stops at 15:00 KST
    raw = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 10}, idx)
    daily = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 97.0, "close": 98.0, "volume": 200},
                         [pd.Timestamp("2026-12-23")])
    bars = prices.to_bars(prices.add_closing_bar(raw, daily, g), g)
    last = bars.iloc[-1]
    assert len(bars) == 7 and last["end"] == pd.Timestamp("2026-12-23 06:30", tz="UTC")
    assert (last["open"], last["high"], last["low"], last["close"], last["volume"]) == (100, 100, 97, 98, 80)
    full = pd.concat([raw, raw.iloc[-1:].set_axis([pd.Timestamp("2026-12-23 06:00", tz="UTC")])])
    assert prices.add_closing_bar(full, daily, g) is full  # a bar Yahoo did deliver is never touched
    assert prices.add_closing_bar(raw.iloc[4:], daily, g).shape[0] == 8  # nor a half-downloaded day


def build(demo, bars, posts, cov):
    scored, _ = sentiment.score(posts, demo, demo.root / "data" / "cache")
    return features.sentiment_features(features.price_features(bars), scored, cov, demo["model"])


def test_future_data_cannot_change_past_features(demo):
    bars, posts, cov = synth.make(demo, NOW, seed=1)
    cut = pd.Timestamp("2026-12-21 05:00", tz="UTC")
    before = build(demo, bars, posts, cov)
    bars2, posts2 = bars.copy(), posts.copy()
    late = bars2["end"] > cut
    bars2.loc[late, ["open", "high", "low", "close"]] *= 1.37
    posts2.loc[posts2["available_at"] > cut, "text"] = "崩盤 暴跌 폭락 crash"
    after = build(demo, bars2, posts2, cov)
    cols = [*features.PRICE, *features.SENTIMENT, "sigma"]
    keep = before["end"] <= cut
    pd.testing.assert_frame_equal(before.loc[keep, cols], after.loc[keep, cols])
    assert not before.loc[~keep, cols].equals(after.loc[~keep, cols])


def test_likes_and_views_never_reach_the_model(demo):
    bars, posts, cov = synth.make(demo, NOW, seed=1)
    loud = posts.assign(likes=9999, views=10**6)
    pd.testing.assert_frame_equal(build(demo, bars, posts, cov)[features.SENTIMENT],
                                  build(demo, bars, loud, cov)[features.SENTIMENT])


def test_uncovered_bars_are_missing_not_quiet(demo):
    bars, posts, cov = synth.make(demo, NOW, seed=1)
    cov["start"] = pd.Timestamp("2026-12-20", tz="UTC")
    f = build(demo, bars, posts, cov)
    assert f.loc[f["end"] < pd.Timestamp("2026-12-21", tz="UTC"), "social"].isna().all()
    assert f.loc[f["end"] > pd.Timestamp("2026-12-21 01:00", tz="UTC"), "social"].notna().all()


def test_label_is_the_next_scheduled_bar_only(demo):
    bars, _, _ = synth.make(demo, NOW, seed=1)
    one = bars[bars["ticker"] == bars["ticker"][0]].sort_values("end")
    f = features.price_features(one.drop(one.index[100]))  # a trading halt
    assert np.isnan(f["y"].iloc[99]) and np.isfinite(f["y"].iloc[98])


def test_training_labels_are_known_before_forecasts(demo, monkeypatch):
    bars, posts, cov = synth.make(demo, NOW, seed=1)
    frame, seen = build(demo, bars, posts, cov), []
    real = model.fit_price
    monkeypatch.setattr(model, "fit_price", lambda t: seen.append(t["next_end"].max()) or real(t))
    out = model.stage1_walk(frame, pd.Timestamp("2026-12-15", tz="UTC"))
    assert seen and all(k <= d["end"].min() for k, (_, d) in zip(seen, out.groupby("day"), strict=True))


@pytest.mark.parametrize("edge,found", [(0.0, False), (0.5, True)])
def test_finds_planted_signal_and_nothing_else(demo, edge, found):
    bars, posts, cov = synth.make(demo, NOW, edge=edge, seed=1)
    r = model.run(build(demo, bars, posts, cov), demo)
    assert (r.permutation_p < 0.05) is found
    assert 0.6 < r.interval_coverage < 0.95
    assert len(r.forecasts) == 10 and (r.forecasts["pred_low"] < r.forecasts["pred_high"]).all()


@pytest.mark.parametrize("text,sign", [
    ("睇好，業績好過預期", 1), ("大跌插水，快啲走", -1), ("唔睇好呢隻", -1), ("聽日幾點開市", 0), ("股價暴涨", 1),
    ("오늘 급등 가즈아", 1), ("폭락이다 손절", -1), ("안 오른다", -1), ("배당 언제 나오나요", 0),
    ("shares surge after strong results", 1), ("downgraded on weak demand", -1), ("not bullish", -1),
])
def test_lexicon(text, sign):
    s = sentiment.lexicon_score(text)
    assert (0 if abs(s) < 0.05 else np.sign(s)) == sign


def test_stance():
    assert sentiment.stance("啱啱買入咗") == "long"
    assert sentiment.stance("손절했습니다") == "short"
    assert sentiment.stance("幾時派息") == "none"


def test_llm_scores_cached_and_bad_labels_rejected(tmp_path):
    calls = []

    class R:
        def raise_for_status(self): ...

        def json(self):
            labels = [{"i": 0, "sentiment": 0.7, "stance": "long", "relevant": True},
                      {"i": 1, "sentiment": 9, "stance": "long", "relevant": True}]
            return {"choices": [{"message": {"content": json.dumps({"labels": labels})}}]}

    def post(url, **kw):
        calls.append(kw)
        return R()

    df = pd.DataFrame({"ticker": ["T", "T"], "text": ["a", "b"]})
    s = sentiment.LLMScorer("k", "http://x", "m", tmp_path / "c.json", post=post)
    assert set(s.score(df, {"T": "Test"})) == {0}
    s.score(df.iloc[:1], {"T": "Test"})
    assert len(calls) == 1


def test_quoted_prices():
    assert levels.quoted_prices("支持位 480 守得住", 500) == [480]
    assert levels.quoted_prices("목표가 8만5천", 80000) == [85000]
    assert levels.quoted_prices("目標 升480%", 500) == []
    assert levels.quoted_prices("今日 480 人", 500) == []


def test_levels_bracket_price(demo):
    bars, _, _ = synth.make(demo, NOW, seed=2)
    b = bars[bars["ticker"] == bars["ticker"][0]]
    lv, price = levels.chart_levels(b), b.sort_values("end")["close"].iloc[-1]
    assert all(x["price"] < price for x in lv["support"]) and all(x["price"] > price for x in lv["resistance"])


def test_ledger_first_forecast_stands_and_is_marked(tmp_path):
    path, target = tmp_path / "p.csv", NOW + pd.Timedelta(hours=1)
    row = {"exchange": "HKEX", "ticker": "T", "price_time": NOW, "price": 100.0, "target_time": target,
           "pred_price": 101.0, "pred_low": 98.0, "pred_high": 104.0, "p_up": 0.6, "position": "FLAT",
           "uses_sentiment": True}
    ledger.append(path, [row], NOW)
    assert len(ledger.append(path, [{**row, "pred_price": 50.0}], NOW)) == 1
    assert len(ledger.append(path, [{**row, "target_time": NOW}], NOW)) == 1  # too late to count
    df = ledger.verify(path, pd.DataFrame({"ticker": ["T"], "end": [target], "close": [102.0]}))
    assert df["pred_price"][0] == 101 and df["direction_hit"][0] and df["inside_range"][0]


def test_demo_end_to_end(demo, tmp_path):
    bars, posts, cov = synth.make(demo, NOW, edge=0.3, seed=3)
    cli.analyse(demo, posts, cov, bars, [], NOW, tmp_path, synthetic=True)
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Synthetic demo" in html and "nan" not in html.lower().replace("finance", "")
    assert len(pd.read_csv(tmp_path / "predictions.csv")) == 10


def test_report_survives_almost_no_social_data(demo, tmp_path):
    bars, posts, cov = synth.make(demo, NOW, seed=3)
    cli.analyse(demo, posts.iloc[:4], cov.iloc[:1], bars, [], NOW, tmp_path, synthetic=True)
    assert "not enough data to score" in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_report_names_sources_without_usable_data(demo, tmp_path):
    bars, posts, coverage = synth.make(demo, NOW, seed=1)
    keep = coverage["source"] != "lihkg"
    cli.analyse(demo, posts[posts["source"] != "lihkg"], coverage[keep], bars, [], NOW, tmp_path, synthetic=True)
    assert "no usable data" in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_retry_replaces_one_source_or_changes_nothing(demo, tmp_path, monkeypatch):
    bars, posts, coverage = synth.make(demo, NOW, seed=1)
    is_lihkg, covered = posts["source"] == "lihkg", coverage["source"] == "lihkg"
    failed = [{"source": "lihkg", "run_id": "old"}, {"source": "naver", "run_id": "n"}]
    cli._save(tmp_path, posts[~is_lihkg], coverage[~covered], bars, failed, NOW)
    before = (tmp_path / "posts.pkl").read_bytes()

    monkeypatch.setattr(sources, "collect", lambda *a, **k: (posts[:0], coverage[:0], []))
    with pytest.raises(SystemExit, match="unchanged"):
        cli._retry(demo, "lihkg", tmp_path)
    assert (tmp_path / "posts.pkl").read_bytes() == before

    fresh = (posts[is_lihkg], coverage[covered], [{"source": "lihkg", "run_id": "new"}])
    monkeypatch.setattr(sources, "collect", lambda *a, **k: fresh)
    merged, cov, _, manifest, now = cli._retry(demo, "lihkg", tmp_path)
    assert now == NOW and len(cov) == len(coverage)
    assert merged["source"].value_counts().to_dict() == posts["source"].value_counts().to_dict()
    assert [(r["run_id"], r.get("superseded", False)) for r in manifest] == [("old", True), ("n", False), ("new", False)]
