"""Export social posts only. Run from the project root with the pulse package installed."""
import argparse
import json
from pathlib import Path

import pandas as pd

from pulse import config
from pulse.sources import collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", action="store_true", help="filter prior Apify data to the current window")
    args = parser.parse_args()
    cfg = config.load()
    now = pd.Timestamp.now(tz="UTC").floor("s")
    start = now - pd.Timedelta(days=cfg["window_days"])
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    if args.cached:
        folder = cfg.root / "data/latest"
        posts = pd.read_pickle(folder / "posts.pkl")
        meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
        collected = meta["collected_at"]
        runs = [r for r in meta["runs"] if r["provider"] == "apify"]
    else:
        from socket import create_connection
        try:
            with create_connection(("api.apify.com", 443), timeout=10):
                pass
        except OSError as exc:
            raise SystemExit(f"Cannot reach Apify: {exc}") from exc
        posts, _, runs = collect(cfg, now, cfg.root / "data/raw" / stamp, social_only=True)
        collected = now.isoformat()
    posts = posts[(posts.kind == "social") & posts.ts.between(start, now)].copy()
    posts = posts.drop_duplicates(["source", "id", "ticker"]).sort_values("ts")
    folder = Path("outputs/social") / (stamp + ("-cached" if args.cached else "-live"))
    folder.mkdir(parents=True)
    posts.to_csv(folder / "posts.csv", index=False, encoding="utf-8-sig")
    rows = []
    for asset in cfg.assets:
        for source in cfg.exchange(asset.exchange)["sources"]:
            subset = posts[(posts.ticker == asset.ticker) & (posts.source == source)]
            rows.append(dict(exchange=asset.exchange, ticker=asset.ticker, name=asset.name, source=source,
                             posts=len(subset), first_utc=subset.ts.min(), last_utc=subset.ts.max()))
    summary = pd.DataFrame(rows)
    summary.to_csv(folder / "coverage.csv", index=False)
    meta = dict(start_utc=str(start), end_utc=str(now), cached=args.cached, collected_at=collected,
                unique_posts=len(posts.drop_duplicates(["source", "id"])), ticker_matches=len(posts),
                runs=runs)
    (folder / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
    print(folder, meta["unique_posts"], len(posts), posts.ts.min(), posts.ts.max())
    print(summary.pivot(index="ticker", columns="source", values="posts").to_string())
    if args.cached or (summary.posts == 0).any() or any(r.get("error") for r in runs):
        print("Partial collection. Inspect coverage.csv and manifest.json.")


if __name__ == "__main__":
    main()
