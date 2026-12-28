"""python -m pulse {estimate|check|run|verify|demo|audit}"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from . import config, costs, features, ledger, model, prices, report, sentiment, summary

log = logging.getLogger("pulse")


def _save(folder: Path, posts, coverage, bars, manifest, now) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    posts.to_pickle(folder / "posts.pkl")
    coverage.to_pickle(folder / "coverage.pkl")
    bars.to_pickle(folder / "bars.pkl")
    (folder / "manifest.json").write_text(json.dumps(
        {"collected_at": now.isoformat(), "runs": manifest}, ensure_ascii=False, indent=1), encoding="utf-8")


def _load(folder: Path):
    if not (folder / "posts.pkl").exists():
        raise SystemExit(f"No saved collection in {folder}. Run without --cached first.")
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    return (*(pd.read_pickle(folder / f"{n}.pkl") for n in ("posts", "coverage", "bars")),
            meta["runs"], pd.Timestamp(meta["collected_at"]))


def analyse(cfg, posts, coverage, bars, manifest, now, out: Path, synthetic: bool, record: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    scored, info = sentiment.score(posts, cfg, cfg.root / "data" / "cache")
    frame = features.price_features(bars)
    frame = features.sentiment_features(frame, scored, coverage, cfg["model"])
    result = model.run(frame, cfg)
    rows = summary.build(cfg, bars, scored, result.forecasts, now)
    # Stamped with the real clock: re-running an old collection after the bar closed is not a forecast.
    made_at = now if synthetic else pd.Timestamp.now(tz="UTC").floor("s")
    book = ledger.append(out / "predictions.csv", rows, made_at) if record else ledger.read(out / "predictions.csv")
    late = [r["ticker"] for r in rows if r["target_time"] <= made_at]
    if record and late:
        log.warning("Not recorded, the target bar has already ended: %s. Prices arrive %d minutes late, so run "
                    "at least that long after a bar ends.", ", ".join(late), cfg["price_delay_minutes"])
    flat = pd.DataFrame(rows)
    flat.to_csv(out / "tickers.csv", index=False)
    result.metrics.to_csv(out / "metrics.csv", index=False)
    cols = ["exchange", "ticker", "end", "next_end", "close", "next_close", "sigma", "z_price", "z_full"]
    cols.extend(["social_sources", "posts_in_view", "news_in_view"])
    audit = source_audit(result.oos, cfg["exchanges"])
    audit.to_csv(out / "source_audit.csv", index=False)
    if not audit["passes"].all():
        log.warning("Insufficient social or news coverage. See source_audit.csv")
    result.oos.reindex(columns=cols).to_csv(out / "oos_forecasts.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({"collected_at": now.isoformat(), "synthetic": synthetic,
                                                   "sentiment": info, "runs": manifest},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    report.render(out / "report.html", cfg=cfg, rows=rows, result=result, bars=bars, posts=scored, coverage=coverage,
                  info=info, now=now, synthetic=synthetic, book=book)
    if len(result.metrics):
        print(result.metrics.drop(columns="model").round(4).to_string(index=False))
        print(f"Sentiment permutation p-value: {result.permutation_p:.3f}")
    else:
        print("Not enough covered bars for an out-of-sample score. See the coverage table in the report.")
    print(f"Report: {out / 'report.html'}")
    return {"rows": rows, "result": result}


def _retry(cfg, source: str, folder: Path):
    """Collect one source again for the saved window and put it in place of the earlier attempt."""
    from .schema import tidy
    from .sources import collect

    posts, coverage, bars, manifest, now = _load(folder)
    raw = cfg.root / "data" / "raw" / f"{now:%Y%m%dT%H%M%S}_retry_{pd.Timestamp.now(tz='UTC'):%Y%m%dT%H%M%S}"
    fresh, cov, runs = collect(cfg, now, raw, only=source)
    if fresh.empty or cov.empty or any(r.get("error") for r in runs):
        raise SystemExit(f"The {source} retry was blocked, incomplete or empty. The saved collection is unchanged.")
    start = now - pd.Timedelta(days=cfg["window_days"])
    posts = tidy(pd.concat([posts[posts["source"] != source], fresh], ignore_index=True), start, now,
                 cfg["latency_minutes"])
    coverage = pd.concat([coverage[coverage["source"] != source], cov], ignore_index=True)
    # Earlier attempts stay in the manifest, so what was tried and paid for remains visible.
    old = [{**r, "superseded": True} if r["source"] in (source, f"{source}_threads") else r for r in manifest]
    manifest = old + runs
    _save(folder, posts, coverage, bars, manifest, now)
    return posts, coverage, bars, manifest, now


def cmd_run(cfg, args) -> None:
    latest = cfg.root / "data" / "latest"
    if args.cached:
        posts, coverage, bars, manifest, now = _load(latest)
    elif args.only:
        posts, coverage, bars, manifest, now = _retry(cfg, args.only, latest)
    else:
        from .sources import collect

        now = pd.Timestamp.now(tz="UTC").floor("s")
        bars = prices.collect(cfg, now)  # free, so it fails before any paid scraping starts
        posts, coverage, manifest = collect(cfg, now, cfg.root / "data" / "raw" / now.strftime("%Y%m%dT%H%M%S"))
        _save(latest, posts, coverage, bars, manifest, now)
        for r in (r for r in manifest if r.get("error")):
            log.error("%s %s: %s", r["source"], r["exchange"], r["error"])
    if posts.empty:
        raise SystemExit("No posts collected. See the errors above and data/latest/manifest.json.")
    analyse(cfg, posts, coverage, bars, manifest, now, cfg.root / "outputs", synthetic=False)


def cmd_verify(cfg, args) -> None:
    path = cfg.root / "outputs" / "predictions.csv"
    now = pd.Timestamp.now(tz="UTC")
    if args.bars:
        bars = pd.read_csv(args.bars, usecols=["ticker", "end", "close"], dtype={"ticker": str})
        if not bars.end.str.contains(r"(?:Z|[+-]\d\d:\d\d)$", na=False).all():
            raise ValueError("Bar ends require an explicit timezone")
        bars["end"] = pd.to_datetime(bars.end, utc=True, format="ISO8601")
        bars["close"] = pd.to_numeric(bars.close)
        if not ((bars.close > 0) & (bars.close < float("inf"))).all():
            raise ValueError("Expected finite positive closing prices")
        if bars.duplicated(["ticker", "end"]).any() or (bars.end > now).any():
            raise ValueError("Duplicate or unfinished bars")
        keys = ledger.read(path).rename(columns={"target_time": "end"})[["ticker", "end"]]
        if keys.merge(bars, on=["ticker", "end"]).empty:
            raise ValueError("No ticker and end matches a forecast")
    else:
        bars = prices.collect(cfg, now)
    df = ledger.verify(path, bars)
    done = df[df["actual"].notna()]
    if done.empty:
        print("No forecast bar has finished yet. Try again after the target times in outputs/predictions.csv.")
        return
    print(done[["ticker", "target_time", "price", "pred_price", "actual", "error_pct", "direction_hit",
                "inside_range"]].round(3).to_string(index=False))
    print(f"\n{len(done)} checked | mean abs error {done['error_pct'].abs().mean():.3f}% "
          f"(no-change forecast {done['naive_error_pct'].abs().mean():.3f}%) | "
          f"direction {done['direction_hit'].astype(float).mean():.0%} | "
          f"inside range {done['inside_range'].astype(float).mean():.0%}")
    if not (cfg.root / "data/latest/posts.pkl").exists():
        print("Ledger updated. Run python scripts/board.py to refresh the assessment snapshot.")
        return
    posts, coverage, bars, manifest, now = _load(cfg.root / "data" / "latest")
    analyse(cfg, posts, coverage, bars, manifest, now, cfg.root / "outputs", synthetic=False, record=False)


def cmd_estimate(cfg, args) -> None:
    total = 0.0
    for ex, spec in cfg["exchanges"].items():
        for s in spec["sources"]:
            usd = costs.worst_case(cfg, ex, s)
            total += usd
            print(f"{ex:5} {s:9} at most ${usd:.2f}")
    print(f"Apify total: at most ${total:.2f} at free-plan prices. Exa: {2 * len(cfg.assets)} searches.")


def cmd_check(cfg, args) -> None:
    import requests

    head = {"Authorization": f"Bearer {config.secret('APIFY_TOKEN')}"}
    me = requests.get("https://api.apify.com/v2/users/me", headers=head, timeout=30)
    print("Apify token:", "ok" if me.ok else f"rejected (HTTP {me.status_code})")
    for spec in cfg["apify"].values():
        r = requests.get(f"https://api.apify.com/v2/acts/{spec['actor'].replace('/', '~')}", headers=head, timeout=30)
        print(f"Actor {spec['actor']}:", "found" if r.ok else f"HTTP {r.status_code}")
    print("Exa key:", "set" if config.secret("EXA_API_KEY", False) else "missing")
    now = pd.Timestamp.now(tz="UTC")
    for a in cfg.assets:
        try:
            print(f"{a.ticker}: {len(prices.download(a.ticker, 5))} recent 30m bars from Yahoo")
        except Exception as err:
            print(f"{a.ticker}: price check failed: {err}")
    if me.ok:
        from .sources.apify import Apify

        channels = sorted({c for s in cfg["exchanges"].values() for c in s["telegram_channels"]})
        items = Apify(config.secret("APIFY_TOKEN"), cfg.root / "data" / "raw" / "check").run(
            cfg["apify"]["telegram"]["actor"], {"channels": channels, "maxMessagesPerChannel": 0}, source="check",
            exchange="all", max_usd=0.05)
        seen = {str(i.get("username", "")).lower(): i for i in items if i.get("type") == "channel"}
        for c in channels:
            i = seen.get(c.lower())
            age = (now - pd.Timestamp(i["lastMessageDate"])).days if i and i.get("lastMessageDate") else None
            print(f"@{c}:", "not found" if not i else
                  f"{i.get('subscribers')} subscribers, last post {f'{age} days ago' if age is not None else 'unknown'}")


def cmd_demo(cfg, args) -> None:
    from . import synth

    demo = synth.demo_config(cfg)
    demo.raw["sentiment"]["backend"] = "lexicon"
    now = pd.Timestamp("2026-12-23 09:00", tz="UTC")
    bars, posts, coverage = synth.make(demo, now, edge=args.edge, seed=args.seed)
    analyse(demo, posts, coverage, bars, [], now, cfg.root / "outputs" / "demo", synthetic=True)


def source_audit(oos, exchanges):
    """Count only sources with observations in the held-out feature windows."""
    rows = []
    for exchange in exchanges:
        sample = oos[oos["exchange"] == exchange]
        windows = [set(filter(None, value.split("|"))) for value in sample["social_sources"].fillna("")]
        sources = set().union(*windows)
        news = int((sample["news_in_view"] > 0).sum())
        rows.append(dict(exchange=exchange, forecasts=len(sample), social_sources="|".join(sorted(sources)),
                         two_source_forecasts=sum(len(w) >= 2 for w in windows),
                         news_forecasts=news, passes=len(sources) >= 2 and news > 0))
    return pd.DataFrame(rows)


def cmd_audit(cfg, args):
    out = cfg.root / "outputs"
    frame = pd.read_csv(out / "oos_forecasts.csv")
    if not {"social_sources", "news_in_view"}.issubset(frame):
        raise SystemExit("Regenerate forecasts with python -m pulse run --cached first.")
    audit = source_audit(frame, cfg["exchanges"])
    print(audit.to_string(index=False))
    if not audit["passes"].all():
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="pulse", description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit", help="check held-out source coverage").set_defaults(fn=cmd_audit)
    sub.add_parser("estimate", help="worst-case scraping cost; needs no keys").set_defaults(fn=cmd_estimate)
    sub.add_parser("check", help="test keys, actors, channels and prices").set_defaults(fn=cmd_check)
    p = sub.add_parser("run", help="collect, score, validate, forecast, report")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--cached", action="store_true", help="reuse the last collection instead of scraping")
    g.add_argument("--only", choices=["lihkg", "naver", "telegram"],
                   help="scrape one source again and merge it into the last collection")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("verify", help="mark earlier forecasts against real prices")
    p.add_argument("--bars", type=Path, help="CSV with ticker, end (timezone required), close")
    p.set_defaults(fn=cmd_verify)
    p = sub.add_parser("demo", help="offline run on synthetic data")
    p.add_argument("--edge", type=float, default=0.25, help="planted effect of mood on the next bar; 0 = none")
    p.add_argument("--seed", type=int, default=3)
    p.set_defaults(fn=cmd_demo)
    args = ap.parse_args(argv)
    args.fn(config.load(args.config), args)
