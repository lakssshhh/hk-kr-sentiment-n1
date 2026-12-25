"""Public Telegram channels, filtered to messages that name one of our assets."""
from __future__ import annotations

import pandas as pd

from .. import costs
from ..schema import anonymise, clean_text

MAX_TICKERS = 3  # a message naming more than this is a market digest, not an opinion on one stock


def parse(items: list[dict], assets, start: pd.Timestamp, cap: int) -> tuple[list[dict], list[dict]]:
    subs = {str(i.get("username", "")).lower(): i.get("subscribers") for i in items if i.get("type") == "channel"}
    messages = [i for i in items if i.get("type") == "message" and i.get("date")]
    # If any channel hit its cap we only claim coverage from where that channel's data begins.
    begins = start
    by_channel: dict[str, list] = {}
    for m in messages:
        by_channel.setdefault(str(m.get("channelUsername", "")).lower(), []).append(m["date"])
    for dates in by_channel.values():
        if len(dates) >= cap:
            begins = max(begins, pd.to_datetime(dates, utc=True).min())
    rows = []
    for m in messages:
        text = clean_text(m.get("text"), (m.get("linkPreview") or {}).get("title"))
        named = [a for a in assets if a.mentioned_in(text)]
        if not 1 <= len(named) <= MAX_TICKERS:
            continue
        channel = str(m.get("channelUsername", "")).lower()
        for asset in named:
            rows.append({
                "id": f"{channel}/{m.get('id')}", "kind": "social", "source": "telegram",
                "exchange": asset.exchange, "ticker": asset.ticker, "ts": m["date"], "text": text,
                "author": anonymise(channel), "author_followers": subs.get(channel),
                "likes": m.get("totalReactions"), "views": m.get("views"), "url": m.get("url"),
            })
    seen = (by_channel or subs) and getattr(items, "complete", True)
    coverage = [{"ticker": a.ticker, "source": "telegram", "start": begins} for a in assets] if seen else []
    return rows, coverage


def keywords(asset) -> list[str]:
    """Substring filters for the actor. A bare "700" would match, and bill, every "$700" or "700億"."""
    if asset.exchange == "KRX":
        return [*asset.aliases, asset.code]
    return [*asset.aliases, f"{asset.code}.HK", f"${asset.code}", f"#{asset.code}", asset.code.zfill(5)] + \
        ([asset.code.zfill(4)] if len(asset.code) < 4 else [])


def collect(client, cfg, exchange: str, start: pd.Timestamp):
    spec, assets = cfg["apify"]["telegram"], cfg.by_exchange(exchange)
    cap = spec["max_messages_per_channel"]
    items = client.run(spec["actor"], {
        "channels": cfg.exchange(exchange)["telegram_channels"], "maxMessagesPerChannel": cap,
        "includeChannelInfo": True, "newerThan": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "keywords": sorted({t for a in assets for t in keywords(a)}), "maxItems": costs.telegram_items(cfg, exchange),
    }, source="telegram", exchange=exchange, max_usd=costs.ceiling(costs.telegram(cfg, exchange)))
    return parse(items, assets, start, cap)
