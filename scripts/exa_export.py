"""Export headline-matched Exa news alongside social sentiment at observed closes."""
import argparse
import json
import re
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from pulse import config, schema, sentiment
from pulse.sources import exa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    cfg = config.load()
    meta = json.loads((args.folder / "manifest.json").read_text(encoding="utf8"))
    start, end = (pd.Timestamp(meta[k]) for k in ("start_utc", "end_utc"))
    if args.refresh:
        stamp = pd.Timestamp.now(tz="UTC").floor("s")
        raw = Path("data/raw") / stamp.strftime("news%Y%m%dT%H%M%S")
        _, runs = exa.collect(config.secret("EXA_API_KEY"), cfg, start, end, raw)
        if any("error" in r for r in runs):
            raise SystemExit("Incomplete Exa refresh. Existing export preserved.")
    else:
        stamp = pd.Timestamp(meta["collected_at"])
        raw = Path("data/raw") / stamp.strftime("%Y%m%dT%H%M%S")
    results = [r for f in sorted(raw.glob("exa_*.json"))
               for r in json.loads(f.read_text(encoding="utf8"))["results"]]
    skip = re.compile(r"stock price,|stock quote|stock forecast|stock chart|stock discussion|"
                      r"wiki|종목 위키|종목토론|일봉 상황|주식토론|股吧|yesdaily|openbell|종토넷", re.I)
    rows = []
    for asset in cfg.assets:
        for item in results:
            title = schema.clean_text(item.get("title"))
            if skip.search(title) or not (asset.mentioned_in(title) or asset.name.lower() in title.lower()):
                continue
            if not item.get("publishedDate"):
                continue
            ts, available = exa.known_at(item["publishedDate"], cfg.exchange(asset.exchange)["timezone"])
            if not start <= ts <= min(end, stamp):
                continue
            rows.append(dict(ticker=asset.ticker, exchange=asset.exchange, published_utc=ts,
                             date_only=available is not None,
                             available_utc=available if available is not None else ts + pd.Timedelta(minutes=5),
                             title=title, url=item["url"], publisher=urlsplit(item["url"]).netloc,
                             score=sentiment.lexicon_score(title), exa_collection_utc=stamp))
    if not rows:
        raise SystemExit("No relevant Exa results.")
    news = (pd.DataFrame(rows).sort_values("published_utc").drop_duplicates(["ticker", "url"])
            .drop_duplicates(["ticker", "title"]).iloc[::-1])
    social = pd.read_csv(args.folder / "posts.csv")
    social["available_utc"] = pd.to_datetime(social.available_at, utc=True)
    social["score"] = social.text.map(sentiment.lexicon_score)
    bars = pd.read_pickle("data/latest/bars.pkl")
    bars = bars[bars.end.between(start, end)].copy()
    for name, data, hours in [("news", news, 72), ("social", social, 24)]:
        counts, means, complete = [], [], []
        for bar in bars.itertuples():
            left = bar.end - pd.Timedelta(hours=hours)
            scores = data.loc[(data.ticker == bar.ticker) & data.available_utc.between(left, bar.end), "score"]
            counts.append(len(scores))
            means.append(scores.mean())
            complete.append(left >= start)
        bars[name + "_count"] = counts
        bars[name + "_mean"] = means
        bars[name + "_window_inside_export"] = complete
    folder = args.folder / "exa"
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(folder / "news.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, df in [("articles", news), ("latest", news.groupby("ticker").head(3)),
                         ("bars", bars[["ticker", "exchange", "start", "end", "close", *bars.columns[-6:]]])]:
            file = folder / (name + ".csv")
            df.to_csv(file, index=False, encoding="utf-8-sig")
            archive.write(file, file.name)
    print(news.groupby("ticker").size(), news.url.nunique(), len(bars), ((bars.news_count>0)&(bars.social_count>0)).sum())


if __name__ == "__main__":
    main()
