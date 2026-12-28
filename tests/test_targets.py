import io
import json
import sys
from pathlib import Path

import pandas as pd
import pytest


def test_target_close(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import check_targets
    end = pd.Timestamp("2026-12-28T02:30Z")
    stop = int(end.timestamp())
    item = {"meta": {"symbol": "0700.HK", "dataGranularity": "30m"},
            "timestamp": [stop-3600, stop-1800, stop],
            "indicators": {"quote": [{"close": [1, 2, 3]}]}}
    def response(*args, **kwargs):
        return io.BytesIO(json.dumps({"chart": {"result": [item]}}).encode())
    monkeypatch.setattr(check_targets, "urlopen", response)
    assert check_targets.observed("0700.HK", end) == 2
    item["timestamp"][1] -= 60
    with pytest.raises(KeyError):
        check_targets.observed("0700.HK", end)
