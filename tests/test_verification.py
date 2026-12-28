from types import SimpleNamespace

import pytest

from pulse import cli, ledger


def test_csv_verification(tmp_path):
    folder = tmp_path / "outputs"
    folder.mkdir()
    path = folder / "predictions.csv"
    path.write_text("made_at,price_time,target_time,ticker,price,pred_price,pred_low,pred_high,actual\n"
                    "2020-01-02T01:30Z,2020-01-02T01:30Z,2020-01-02T02:30Z,0700.HK,100,102,95,105,\n")
    csv = tmp_path / "bars.csv"
    cfg = SimpleNamespace(root=tmp_path)
    args = SimpleNamespace(bars=csv)
    for end in ["10:30", "11:30+08:00"]:
        csv.write_text(f"ticker,end,close\n0700.HK,2020-01-02T{end},101\n")
        with pytest.raises(ValueError):
            cli.cmd_verify(cfg, args)
    csv.write_text("ticker,end,close\n0700.HK,2020-01-02T10:30+08:00,101\n")
    cli.cmd_verify(cfg, args)
    assert ledger.read(path).actual.iloc[0] == 101
