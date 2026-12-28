"""Consistency checks for the published assessment files."""
import csv
import math
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parents[1] / "outputs"


def rows(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_no_future_bar_in_training_origin():
    checks = rows("historical_checks")
    assert checks
    assert all(r["origin"] < r["target"] for r in checks)
    assert len({(r["ticker"], r["target"]) for r in checks}) == len(checks)


def test_error_units():
    errors = []
    for r in rows("historical_checks"):
        error = abs(float(r["predicted"]) / float(r["actual"]) - 1) * 10000
        assert math.isclose(error, float(r["error_bps"]))
        errors.append(error)
    full = next(r for r in rows("metrics") if r["model"] == "full")
    assert math.isclose(mean(errors), float(full["mae_bps"]))


def test_direction_denominator():
    hits = []
    for r in rows("historical_checks"):
        price, actual, forecast = (float(r[k]) for k in ("close", "actual", "predicted"))
        if price == actual:
            assert r["hit"] == ""
        else:
            hits.append(int((forecast - price) * (actual - price) > 0))
            assert int(r["hit"]) == hits[-1]
    full = next(r for r in rows("metrics") if r["model"] == "full")
    assert math.isclose(mean(hits), float(full["hit"]))


def test_board_matches_ledger():
    ledger = {(p["ticker"], p["target_time"]): p for p in rows("predictions")}
    for r in rows("market_board"):
        entry = ledger[r["ticker"], r["target_utc"]]
        assert entry["made_at"] < entry["target_time"]
        assert float(entry["pred_price"]) == float(r["forecast"])
        assert entry["position"] == r["model"]


def test_levels():
    board = rows("market_board")
    for exchange in ("HKEX", "KRX"):
        group = [r for r in board if r["exchange"] == exchange]
        assert len({r["ticker"] for r in group}) == 5
        for r in group:
            assert float(r["support"]) < float(r["close"]) < float(r["resistance"])


def test_source_audit_totals():
    sample = rows("oos_forecasts")
    for audit in rows("source_audit"):
        group = [r for r in sample if r["exchange"] == audit["exchange"]]
        assert len(group) == int(audit["forecasts"])
        assert sum(int(r["news_in_view"]) > 0 for r in group) == int(audit["news_forecasts"])
        windows = [set(filter(None, r["social_sources"].split("|"))) for r in group]
        assert sum(len(w) >= 2 for w in windows) == int(audit["two_source_forecasts"])
        assert "|".join(sorted(set().union(*windows))) == audit["social_sources"]
