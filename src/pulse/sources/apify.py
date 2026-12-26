"""Small Apify REST client: start a run, wait, page through its dataset, keep a manifest."""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import requests

API = "https://api.apify.com/v2"
DONE = {"SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"}
# Actors can end SUCCEEDED although the site blocked them, and only say so in the status message.
BLOCKED = re.compile(r"\b[1-9]\d* request\(s\) failed|not an empty result", re.I)

log = logging.getLogger("pulse")


class ApifyError(RuntimeError):
    pass


class Items(list):
    """Dataset rows. `complete` is False if the run stopped early, so gaps must not be read as silence."""

    complete = True


class Apify:
    def __init__(self, token: str, raw_dir: str | Path, session: requests.Session | None = None):
        self.http = session or requests.Session()
        # Header, not query string: tokens in URLs end up in logs.
        self.http.headers["Authorization"] = f"Bearer {token}"
        self.raw_dir = Path(raw_dir)
        self.manifest: list[dict] = []

    def _call(self, method: str, path: str, idempotent: bool = True, **kw):
        for attempt in range(5):
            try:
                resp = self.http.request(method, f"{API}{path}", timeout=90, **kw)
            except requests.RequestException:
                if not idempotent or attempt == 4:  # never start a paid run twice by accident
                    raise
                time.sleep(2**attempt)
                continue
            if resp.status_code == 429 or (resp.status_code >= 500 and idempotent):
                time.sleep(2**attempt)
                continue
            if resp.status_code >= 400:
                raise ApifyError(f"{method} {path}: HTTP {resp.status_code} {resp.text[:300]}")
            return resp.json()
        raise ApifyError(f"{method} {path}: gave up after 5 attempts")

    def run(self, actor: str, run_input: dict, *, source: str, exchange: str, max_usd: float,
            timeout_s: int = 1800) -> list[dict]:
        slug = actor.replace("/", "~")
        run = self._call("POST", f"/acts/{slug}/runs", idempotent=False, json=run_input,
                         params={"maxTotalChargeUsd": max_usd})["data"]
        deadline = time.time() + timeout_s
        while run["status"] not in DONE:
            if time.time() > deadline:
                raise ApifyError(f"{actor} run {run['id']} still {run['status']} after {timeout_s}s")
            run = self._call("GET", f"/actor-runs/{run['id']}", params={"waitForFinish": 30})["data"]
        items = Items(self._items(run["defaultDatasetId"]))
        message = run.get("statusMessage") or ""
        blocked = bool(BLOCKED.search(message))
        items.complete = (run["status"] == "SUCCEEDED" and not blocked
                          and (run.get("usageTotalUsd") or 0) < 0.95 * max_usd)
        if blocked:
            log.warning("%s/%s is incomplete: %s", exchange, source, message)
        self.manifest.append({
            "provider": "apify", "source": source, "exchange": exchange, "actor": actor,
            "run_id": run["id"], "dataset_id": run["defaultDatasetId"], "build": run.get("buildNumber"),
            "status": run["status"], "started_at": run.get("startedAt"), "usage_usd": run.get("usageTotalUsd"),
            "items": len(items), "complete": items.complete, "status_message": message, "input": run_input,
        })
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        (self.raw_dir / f"{source}_{exchange}_{run['id']}.json").write_text(
            json.dumps(items, ensure_ascii=False), encoding="utf-8")
        if run["status"] != "SUCCEEDED" and not items:
            raise ApifyError(f"{actor} run {run['id']} ended {run['status']} with no data")
        return items

    def _items(self, dataset: str, page: int = 1000) -> list[dict]:
        out: list[dict] = []
        while True:
            batch = self._call("GET", f"/datasets/{dataset}/items",
                               params={"format": "json", "clean": "true", "offset": len(out), "limit": page})
            out += batch
            if len(batch) < page:
                return out
