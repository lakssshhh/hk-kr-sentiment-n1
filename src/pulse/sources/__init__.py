"""Collects every source and reports how much of the window each one really covered."""
from __future__ import annotations

import logging
from functools import partial

import pandas as pd

from ..config import Config, secret
from ..schema import tidy, to_frame
from . import exa, lihkg, naver, telegram
from .apify import Apify

log = logging.getLogger("pulse")


def collect(cfg: Config, now: pd.Timestamp, raw_dir) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Returns posts, coverage (ticker, source, start) and the Apify/Exa run manifest."""
    start = now - pd.Timedelta(days=cfg["window_days"])
    client = Apify(secret("APIFY_TOKEN"), raw_dir)
    rows: list[dict] = []
    coverage: list[dict] = []
    jobs = {"lihkg": partial(lihkg.collect, end=now), "naver": naver.collect, "telegram": telegram.collect}
    for ex, spec in cfg["exchanges"].items():
        for source in spec["sources"]:
            try:
                got, cov = jobs[source](client, cfg, ex, start)
            except Exception as err:  # one broken actor must not hide the others
                log.error("%s/%s failed: %s", ex, source, err)
                client.manifest.append({"provider": "apify", "source": source, "exchange": ex, "error": str(err)})
                continue
            log.info("%s/%s: %d rows", ex, source, len(got))
            rows += got
            coverage += cov
    news, news_manifest = exa.collect(secret("EXA_API_KEY"), cfg, start, now, raw_dir)
    rows += news
    posts = tidy(to_frame(rows), start, now, cfg["latency_minutes"])
    cov = pd.DataFrame(coverage, columns=["ticker", "source", "start"])
    cov["start"] = pd.to_datetime(cov["start"], utc=True).astype("datetime64[ns, UTC]")
    return posts, cov, client.manifest + news_manifest
