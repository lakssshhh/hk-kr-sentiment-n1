"""Recent news from Exa."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

from ..schema import clean_text

URL = "https://api.exa.ai/search"


def known_at(published: str, tz: str) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    """(timestamp, earliest usable time).

    Exa returns date-only articles as 00:00:00Z. Taken literally, a story published after the
    close would look known before the open. Those become usable at the end of that local day.
    """
    ts = pd.Timestamp(published)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    if ts == ts.normalize():
        return ts, (pd.Timestamp(ts.date(), tz=tz) + pd.Timedelta(days=1)).tz_convert("UTC")
    return ts, None


def parse(results: list[dict], asset, tz: str) -> list[dict]:
    rows = []
    for r in results:
        text = clean_text(r.get("title"), r.get("text"))
        if not r.get("publishedDate") or not asset.mentioned_in(text):
            continue
        ts, available = known_at(r["publishedDate"], tz)
        rows.append({"id": r["url"], "kind": "news", "source": "exa", "exchange": asset.exchange,
                     "ticker": asset.ticker, "ts": ts.isoformat(),
                     "available_at": available.isoformat() if available is not None else None,
                     "text": text, "url": r["url"]})
    return rows


def _search(key: str, body: dict) -> dict:
    for attempt in range(5):
        resp = requests.post(URL, headers={"x-api-key": key}, json=body, timeout=60)
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(2**attempt)
            continue
        if resp.status_code >= 400:
            raise RuntimeError(f"Exa HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()
    raise RuntimeError("Exa: gave up after 5 attempts")


def collect(key: str, cfg, start, end, raw_dir) -> tuple[list[dict], list[dict]]:
    rows, manifest = [], []
    word = {"HKEX": "股價 最新消息", "KRX": "주가 뉴스"}
    for asset in cfg.assets:
        queries = [f"{asset.name} {asset.ticker} stock latest news",
                   f"{asset.aliases[0]} {word.get(asset.exchange, '')}".strip()]
        for query in queries:
            body = {"query": query, "type": "auto", "numResults": cfg["exa"]["results_per_query"],
                    "startPublishedDate": start.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                    "endPublishedDate": end.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                    "contents": {"text": {"maxCharacters": cfg["exa"]["max_characters"]}}}
            entry = {"provider": "exa", "source": "exa", "exchange": asset.exchange, "input": body}
            manifest.append(entry)
            try:
                data = _search(key, body)
            except (RuntimeError, requests.RequestException) as err:
                entry["error"] = str(err)
                continue
            entry |= {"request_id": data.get("requestId"), "items": len(data.get("results", [])),
                      "usage_usd": (data.get("costDollars") or {}).get("total")}
            Path(raw_dir).mkdir(parents=True, exist_ok=True)
            (Path(raw_dir) / f"exa_{data.get('requestId', len(manifest))}.json").write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8")
            rows += parse(data.get("results", []), asset, cfg.exchange(asset.exchange)["timezone"])
    return rows, manifest
