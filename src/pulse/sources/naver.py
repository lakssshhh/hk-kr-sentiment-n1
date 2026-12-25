"""Naver Finance stock discussion rooms (종목토론실)."""
from __future__ import annotations

import pandas as pd

from .. import costs
from ..schema import anonymise, clean_text


def parse(items: list[dict], assets, start: pd.Timestamp, cap: int) -> tuple[list[dict], list[dict]]:
    rows, coverage = [], []
    for asset in assets:
        posts = [i for i in items if i.get("type") == "post" and str(i.get("stockCode")) == asset.code]
        # No posts counts as silence only if the actor says so. Otherwise the stock was never reached.
        quiet = any(i.get("type") == "notice" and i.get("code") == "no_results"
                    and asset.code in str(i.get("input")) for i in items)
        if posts or quiet:
            # Newest first, so hitting the cap means everything older is missing, not silent.
            stamps = pd.to_datetime([p["writtenAt"] for p in posts if p.get("writtenAt")], utc=True)
            truncated = (len(posts) >= cap or not getattr(items, "complete", True)) and len(stamps)
            coverage.append({"ticker": asset.ticker, "source": "naver",
                             "start": max(start, stamps.min()) if truncated else start})
        for p in posts:
            if p.get("postType") == "itemNewsPrice" or p.get("isCleanbotPassed") is False:
                continue  # automatic price alerts echo the target; the rest is flagged abuse
            title, body = p.get("title") or "", p.get("text") or ""
            rows.append({
                "id": str(p.get("postId")), "kind": "social", "source": "naver", "exchange": asset.exchange,
                "ticker": asset.ticker, "ts": p.get("writtenAt"),
                "text": clean_text(title, body),
                "author": anonymise(p.get("authorProfileId") or p.get("author")),
                "likes": p.get("likes"), "dislikes": p.get("dislikes"), "views": p.get("views"),
                "verified_holder": p.get("isHolderVerified"), "url": p.get("url"),
            })
    return rows, coverage


def collect(client, cfg, exchange: str, start: pd.Timestamp):
    spec, assets = cfg["apify"]["naver"], cfg.by_exchange(exchange)
    cap = spec["max_posts_per_stock"]
    items = client.run(spec["actor"], {
        "stocks": [a.code for a in assets],
        "dateFrom": start.tz_convert("Asia/Seoul").strftime("%Y-%m-%d"),
        "maxResults": cap,
    }, source="naver", exchange=exchange, max_usd=costs.ceiling(costs.naver(cfg, exchange)))
    return parse(items, assets, start, cap)
