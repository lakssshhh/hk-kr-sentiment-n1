"""LIHKG: keyword search for threads, then open a sample of them for the replies."""
from __future__ import annotations

import math
import re
import time

import pandas as pd

from .. import costs
from ..schema import anonymise, clean_text

FINANCE = re.compile(r"股|財經|投資|港紙|沽|揸|升|跌|倉|牛熊|窩輪|期權|業績|恒指|大市|目標價|\d+蚊|\.HK"
                     r"|營運|營收|採購|收購|晶片|銷量|工廠|裁員|市值", re.I)


def on_topic(thread: dict, asset) -> bool:
    text = clean_text(thread.get("title"), thread.get("content"))
    # Site-wide search also returns phones, food and cars, so ask for a finance signal too.
    return asset.mentioned_in(text) and bool(FINANCE.search(f"{thread.get('category') or ''} {text}"))


def pick(threads: list[dict], k: int) -> list[dict]:
    """k threads spread evenly over time. Picking by reply count would use the future."""
    threads = sorted(threads, key=lambda t: t.get("created_at") or "")
    if len(threads) <= k:
        return threads
    step = (len(threads) - 1) / max(k - 1, 1)
    return [threads[round(i * step)] for i in range(k)]


def _row(item: dict, asset, text: str, rid: str) -> dict:
    return {
        "id": rid, "kind": "social", "source": "lihkg", "exchange": asset.exchange, "ticker": asset.ticker,
        "ts": item.get("created_at"), "text": text, "author": anonymise(item.get("author")),
        "likes": item.get("like_count"), "dislikes": item.get("dislike_count"),
        "replies": item.get("reply_count"),
        "url": item.get("thread_url") or f"https://lihkg.com/thread/{item.get('thread_id')}",
    }


def collect(client, cfg, exchange: str, start: pd.Timestamp, end: pd.Timestamp | None = None):
    spec, assets = cfg["apify"]["lihkg"], cfg.by_exchange(exchange)
    cap = spec["max_threads_per_keyword"]
    # The actor counts days back from today, which is later than the window's end when a source is retried.
    days = max(math.ceil((pd.Timestamp.now(tz="UTC") - start) / pd.Timedelta(days=1)), 1)
    found = {}
    for keyword in dict.fromkeys(k for a in assets for k in a.search):
        if found:
            time.sleep(spec["pause_seconds"])
        found[keyword] = client.run(spec["actor"], {
            "mode": "search", "keywords": [keyword], "maxItems": cap, "order": "desc_create_time", "dateFrom": f"{days}d",
        }, source="lihkg", exchange=exchange, max_usd=costs.ceiling(costs.lihkg_search(cfg)))

    rows, coverage, owner = [], [], {}
    for asset in assets:
        hits = {}
        starts = []
        for keyword in asset.search:
            got = [t for t in found[keyword] if t.get("created_at")]
            hits |= {str(t["thread_id"]): t for t in got if on_topic(t, asset)
                     and (end is None or pd.Timestamp(t["created_at"]) <= end)}
            starts.append(max(start, min(pd.to_datetime([t["created_at"] for t in got], utc=True)))
                          if len(got) >= cap else start)
        # Nothing at all for any keyword means the search is broken, not that nobody posted.
        if any(found.values()) and all(getattr(found[k], "complete", True) for k in asset.search):
            coverage.append({"ticker": asset.ticker, "source": "lihkg", "start": max(starts, default=start)})
        for tid, t in hits.items():
            rows.append(_row(t, asset, clean_text(t.get("title"), t.get("own_text") or t.get("content")), tid))
        for t in pick(list(hits.values()), spec["threads_opened_per_asset"]):
            owner.setdefault(str(t["thread_id"]), []).append(asset)

    if owner:
        time.sleep(spec["pause_seconds"])
        opened = client.run(spec["actor"], {
            "mode": "thread", "threadIds": list(owner), "maxItems": len(owner),
            "maxReplies": spec["max_replies_per_thread"],
        }, source="lihkg_threads", exchange=exchange, max_usd=costs.ceiling(costs.lihkg_threads(cfg, exchange)))
        for item in opened:
            if not item.get("reply_id"):
                continue
            text = clean_text(item.get("own_text") or item.get("content"))
            for asset in owner.get(str(item.get("thread_id")), []):
                rows.append(_row(item, asset, text, str(item["reply_id"])))
    return rows, coverage
