"""Build the December assessment from exported tables, without keys or network access."""
import ast
import csv
import math
from pathlib import Path
from statistics import mean

from jinja2 import Environment, FileSystemLoader

root = Path(__file__).resolve().parents[1]
out = root / "outputs"


def read(name):
    with (out / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def build():
    ledger = {(r["ticker"], r["target_time"]): r for r in read("predictions")}
    tests = []
    for r in read("oos_forecasts"):
        price, actual, sigma = (float(r[k]) for k in ["close", "next_close", "sigma"])
        pred = price * math.exp(float(r["z_full"]) * sigma)
        tests.append(dict(exchange=r["exchange"], ticker=r["ticker"], origin=r["end"], target=r["next_end"],
                          close=price, predicted=pred, actual=actual, error_bps=abs(pred / actual - 1) * 10000,
                          baseline_bps=abs(price / actual - 1) * 10000,
                          hit=int((pred-price)*(actual-price) > 0) if actual != price else None))
    write("historical_checks", tests)
    rows = []
    for r in read("tickers"):
        p = ledger[r["ticker"], r["target_time"]]
        assert p["made_at"] < p["target_time"] and float(p["price"]) == float(r["price"])
        price, pred = float(p["price"]), float(p["pred_price"])
        change = 100 * (pred / price - 1)
        hist = sorted([t for t in tests if t["ticker"] == r["ticker"]], key=lambda t: t["origin"])
        rows.append(dict(exchange=r["exchange"], ticker=r["ticker"], name=r["name"], currency=r["currency"],
                         mentions=int(r["mentions"]), social=float(r["sentiment"]), news=float(r["news_sentiment"]),
                         price_utc=p["price_time"], close=price, support=ast.literal_eval(r["support"])[0]["price"],
                         resistance=ast.literal_eval(r["resistance"])[0]["price"], target_utc=p["target_time"],
                         forecast=pred, change_pct=change, direction="Up" if change > 0 else "Down" if change < 0 else "Flat",
                         model=p["position"], crowd=r["crowd_position"].replace("none stated", "too few posts"),
                         actual=p["actual"], error_pct=p["error_pct"], checks=len(hist),
                         mae_bps=mean(t["error_bps"] for t in hist)))
    rows.sort(key=lambda r: (r["exchange"], -r["mentions"]))
    write("market_board", rows)
    hits = [r["hit"] for r in tests if r["hit"] is not None]
    mae = mean(t["error_bps"] for t in tests)
    baseline = mean(t["baseline_bps"] for t in tests)
    assert math.isclose(mae, float(read("metrics")[-1]["mae_bps"]))
    done = [r for r in ledger.values() if r["actual"]]
    forward = None
    if done:
        forward = dict(hits=sum(r["direction_hit"].lower() == "true" for r in done),
                       error=mean(abs(float(r["error_pct"])) for r in done),
                       naive=mean(abs(float(r["naive_error_pct"])) for r in done))
    env = Environment(loader=FileSystemLoader(root / "scripts"), autoescape=True)
    html = env.get_template("board.html.j2").render(forward=forward, replay=out.name == "replay", rows=rows, tests=tests, hits=hits, mae=mae, baseline=baseline,
                                                   metrics=read("metrics"), checked=sum(bool(r["actual"]) for r in rows))
    (out / "market_board.html").write_text(html, encoding="utf8")
    print(len(tests), sum(hits), len(hits), mae, baseline)


if __name__ == "__main__":
    build()
