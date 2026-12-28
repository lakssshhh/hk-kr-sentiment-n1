from pathlib import Path
import json
import pandas as pd
import board
from pulse import cli, config, schema
from pulse.sources import lihkg


def replay():
    cfg = config.load()
    posts, cov, bars, runs, now = cli._load(Path("data/latest"))
    start = now - pd.Timedelta(days=cfg["window_days"])
    rows = []
    for path in sorted(Path("data/raw").rglob("lihkg_HKEX_*.json")):
        for t in json.loads(path.read_bytes()):
            if not t.get("created_at") or not start <= pd.Timestamp(t["created_at"]) <= now:
                continue
            for asset in cfg.by_exchange("HKEX"):
                if lihkg.on_topic(t, asset):
                    text = schema.clean_text(t["title"], t.get("own_text") or t.get("content"))
                    rows.append(lihkg._row(t, asset, text, str(t["thread_id"])))
    merged = schema.tidy(pd.concat([posts, schema.to_frame(rows)], ignore_index=True),
                         start, now, cfg["latency_minutes"])
    sample = merged[merged.source == "lihkg"]
    print(sample[["ticker", "ts", "id"]])
    out = Path("outputs/replay")
    out.mkdir(exist_ok=True)
    sample[["ticker", "ts", "id", "url"]].to_csv(out / "threads.csv", index=False)
    (out / "predictions.csv").write_bytes(Path("outputs/predictions.csv").read_bytes())
    cli.analyse(cfg, merged, cov, bars, runs, now, out, synthetic=False, record=False)
    board.out = out
    board.build()


if __name__ == "__main__":
    replay()
