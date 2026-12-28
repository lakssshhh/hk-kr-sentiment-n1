import pandas as pd

from pulse.cli import source_audit


def test_audit_counts_distinct_social_sources_per_exchange():
    frame = pd.DataFrame(dict(exchange=["HKEX", "HKEX", "KRX", "KRX"],
                              social_sources=["telegram", "telegram", "naver|telegram", ""],
                              news_in_view=[2, 3, 0, 1]))
    report = source_audit(frame, ["HKEX", "KRX", "missing"])
    assert report.passes.tolist() == [False, True, False]
    assert report.two_source_forecasts.tolist() == [0, 1, 0]
    frame["news_in_view"] = 0
    assert not source_audit(frame, ["KRX"]).passes.any()
