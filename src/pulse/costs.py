"""Worst-case price of each Apify run, from the limits and list prices in config.yaml."""
from __future__ import annotations

HEADROOM = 1.15  # the ceiling sits above the worst case, so it stops surprises and not normal runs


def naver(cfg, exchange: str) -> float:
    s = cfg["apify"]["naver"]
    return len(cfg.by_exchange(exchange)) * (s["usd_per_stock"] + s["max_posts_per_stock"] * s["usd_per_post"])


def lihkg_search(cfg, exchange: str) -> float:
    s = cfg["apify"]["lihkg"]
    keywords = sum(len(a.search) for a in cfg.by_exchange(exchange))
    return s["usd_start"] + keywords * s["max_threads_per_keyword"] * s["usd_per_result"]


def lihkg_threads(cfg, exchange: str) -> float:
    s = cfg["apify"]["lihkg"]
    threads = len(cfg.by_exchange(exchange)) * s["threads_opened_per_asset"]
    return s["usd_start"] + threads * (s["usd_per_thread"] + s["max_replies_per_thread"] * s["usd_per_reply"])


def telegram_items(cfg, exchange: str) -> int:
    """Every channel at its cap plus one info row each, so the item limit cannot starve a channel."""
    return len(cfg.exchange(exchange)["telegram_channels"]) * (cfg["apify"]["telegram"]["max_messages_per_channel"] + 1)


def telegram(cfg, exchange: str) -> float:
    return telegram_items(cfg, exchange) * cfg["apify"]["telegram"]["usd_per_item"]


def ceiling(usd: float) -> float:
    return round(usd * HEADROOM + 0.02, 2)


def worst_case(cfg, exchange: str, source: str) -> float:
    return {"naver": naver, "telegram": telegram,
            "lihkg": lambda c, e: lihkg_search(c, e) + lihkg_threads(c, e)}[source](cfg, exchange)
