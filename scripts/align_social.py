"""Align a social export to the first scheduled close at or after availability."""
import argparse
import zipfile
from pathlib import Path

import pandas as pd

from pulse import config, prices


def align(posts, bars, cfg):
    posts = posts.copy()
    for col in ["ts", "available_at"]:
        posts[col] = pd.to_datetime(posts[col], utc=True, format="ISO8601").astype(prices.UTC_NS)
    assert (posts.available_at >= posts.ts).all()
    telegram = posts.source.eq("telegram")
    posts["telegram_reactions"] = posts.likes.where(telegram)
    posts.loc[telegram, "likes"] = pd.NA
    posts["telegram_subscribers"] = posts.author_followers.where(telegram)
    posts.loc[telegram, "author_followers"] = pd.NA
    parts = []
    for exchange, group in posts.groupby("exchange"):
        grid = prices.grid(cfg.exchange(exchange)["calendar"], group.ts.min() - pd.Timedelta(days=1),
                           group.available_at.max() + pd.Timedelta(days=15), cfg["bar_minutes"])
        parts.append(pd.merge_asof(group.sort_values("available_at"), grid[["start", "end"]],
                                   left_on="available_at", right_on="end", direction="forward"))
    keys = ["exchange", "ticker", "start", "end"]
    out = pd.concat(parts).merge(bars[keys + ["open", "high", "low", "close", "volume"]],
                                 on=keys, how="left", validate="many_to_one")
    assert len(out) == len(posts) and (out.end >= out.available_at).all()
    out["status"] = out.close.notna().map({True: "matched", False: "price_unavailable"})
    out["delay_minutes"] = (out.available_at - out.ts).dt.total_seconds() / 60
    out["within_24h_lookback"] = (out.end - out.available_at) <= pd.Timedelta(hours=24)
    return out.rename(columns={"ts": "posted_utc", "available_at": "available_utc",
                               "start": "bar_start_utc", "end": "bar_end_utc"}).sort_values("posted_utc")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    cfg = config.load()
    folder = args.folder
    posts = pd.read_csv(folder / "posts.csv", dtype={"id": str, "author": str}, keep_default_na=False,
                        na_values=[""])
    out = align(posts, pd.read_pickle(cfg.root / "data/latest/bars.pkl"), cfg)
    for c in ["likes", "reposts", "views", "author_followers", "telegram_subscribers", "telegram_reactions"]:
        out[c] = out[c].astype("Int64")
    counts = out.groupby(["exchange", "ticker", "source", "status"]).size().reset_index(name="post_matches")
    out.to_csv(folder / "aligned.csv", index=False, encoding="utf-8-sig")
    counts.to_csv(folder / "alignment_counts.csv", index=False)
    with zipfile.ZipFile(folder / "aligned.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ["aligned.csv", "alignment_counts.csv", "manifest.json"]:
            archive.write(folder / name, name)
    print(out.groupby(["exchange", "status"]).size())
    print(out.groupby("source")[["likes", "telegram_reactions", "views", "reposts", "author_followers",
                                 "telegram_subscribers", "text"]].count().to_string())
    print(out.delay_minutes.value_counts().head(), out.groupby("status").bar_end_utc.max())


if __name__ == "__main__":
    main()
