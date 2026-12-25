"""How often does the pipeline claim sentiment helps, when it does and when it does not?

Runs the full model on synthetic markets with a known mood effect. Takes about a minute.
"""
import logging
from pathlib import Path

import pandas as pd

from pulse import config, features, model, sentiment, synth

SEEDS = 8
logging.disable(logging.WARNING)
cfg = synth.demo_config(config.load(Path(__file__).resolve().parents[1] / "config.yaml"))
cfg.raw["sentiment"]["backend"] = "lexicon"
cfg.raw["model"]["permutations"] = 60
now = pd.Timestamp("2026-12-23 09:00", tz="UTC")
print("edge  sentiment detected (p < 0.05)  mean range coverage")
for edge in (0.0, 0.25, 0.5):
    hits, cover = 0, []
    for seed in range(SEEDS):
        bars, posts, coverage = synth.make(cfg, now, edge=edge, seed=seed)
        scored, _ = sentiment.score(posts, cfg, cfg.root / "data" / "cache")
        frame = features.sentiment_features(features.price_features(bars), scored, coverage, cfg["model"])
        r = model.run(frame, cfg)
        hits += r.permutation_p < 0.05
        cover.append(r.interval_coverage)
    print(f"{edge:4}  {hits} of {SEEDS}{'':26}{sum(cover) / SEEDS:.0%}")
