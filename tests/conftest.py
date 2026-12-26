from pathlib import Path

import pandas as pd
import pytest

from pulse import config, synth

ROOT = Path(__file__).resolve().parents[1]
NOW = pd.Timestamp("2026-12-23 09:00", tz="UTC")


@pytest.fixture
def cfg():
    c = config.load(ROOT / "config.yaml")
    c.raw["apify"]["lihkg"]["pause_seconds"] = 0
    return c


@pytest.fixture
def demo(cfg):
    d = synth.demo_config(cfg)
    d.raw["sentiment"]["backend"] = "lexicon"
    d.raw["model"]["permutations"] = 40
    return d
