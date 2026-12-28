"""Self-contained visual report: one HTML file, no network needed to open it."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader

from .features import _hours

W, H, PAD_R = 640, 190, 118


def money(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.2f}"


def _price_svg(cfg, row: dict, bars: pd.DataFrame, posts: pd.DataFrame, now) -> str:
    b = bars[(bars["ticker"] == row["ticker"]) & (bars["end"] >= now - pd.Timedelta(days=cfg["window_days"]))]
    b = b.sort_values("end").reset_index(drop=True)
    if len(b) < 2:
        return ""
    tz = cfg.exchange(row["exchange"])["timezone"]
    lines = [(lv["price"], "S", "var(--ink2)") for lv in row["support"][:1]] + \
            [(lv["price"], "R", "var(--ink2)") for lv in row["resistance"][:1]] + \
            [(lv["price"], "Crowd", "var(--accent)") for lv in row["crowd_levels"][:1]]
    ys = [*b["low"], *b["high"], row["pred_low"], row["pred_high"], *[v for v, *_ in lines]]
    lo, hi = min(ys), max(ys)
    pad = (hi - lo) * 0.06
    lo, hi = lo - pad, hi + pad
    n = len(b)
    x = lambda i: 6 + i * (W - PAD_R - 6) / n  # bars are evenly spaced; closed hours take no room
    y = lambda v: 8 + (hi - v) / (hi - lo) * (H - 16)
    out = [f'<svg class="plot" viewBox="0 0 {W} {H + 74}" role="img" aria-label="{row["name"]}: price, levels, '
           f'forecast and crowd mood over {cfg["window_days"]} days">']
    days = b["end"].dt.tz_convert(tz).dt.strftime("%d %b")
    marks = [i for i in range(n) if i == 0 or days[i] != days[i - 1]]
    for k, i in enumerate(marks):
        out.append(f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="4" y2="{H + 58}" class="grid"/>')
        if k % 2 == 0:
            out.append(f'<text x="{x(i) + 2:.1f}" y="{H + 71}" class="tick">{days[i]}</text>')
    # Direct labels at the right edge, pushed apart when levels sit close together.
    tags = sorted([(y(v), f"{name} {money(v)}", c, v) for v, name, c in lines] +
                  [(y(row["pred_price"]), f"n+1 {money(row['pred_price'])}", "var(--ink)", None)])
    at = -99.0
    for ty, label, _, _ in tags:
        at = max(ty + 4, at + 15)
        out.append(f'<text x="{W - PAD_R + 14}" y="{min(at, H + 4):.1f}" class="tag">{label}</text>')
    for v, name, c in lines:
        out.append(f'<line x1="6" x2="{W - PAD_R + 10}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{c}" '
                   f'stroke-width="1" stroke-dasharray="{"2 3" if name == "Crowd" else "5 4"}"/>')
    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(b["close"]))
    out.append(f'<polyline points="{pts}" fill="none" stroke="var(--price)" stroke-width="2" stroke-linejoin="round"/>')
    fx = x(n)
    out.append(f'<rect x="{fx - 3:.1f}" width="6" y="{y(row["pred_high"]):.1f}" rx="3" '
               f'height="{max(y(row["pred_low"]) - y(row["pred_high"]), 2):.1f}" fill="var(--price)" opacity=".28"/>'
               f'<circle cx="{fx:.1f}" cy="{y(row["pred_price"]):.1f}" r="4" fill="var(--price)" '
               f'stroke="var(--card)" stroke-width="2"/>')
    # Mood per bar: average sentiment of posts that became usable during the bar (or the gap before it).
    s = posts[(posts["ticker"] == row["ticker"]) & (posts["kind"] == "social")]
    when, val = _hours(s["available_at"]), s["sentiment"].to_numpy(float)
    ends = _hours(b["end"])
    mid = H + 34
    out.append(f'<line x1="6" x2="{W - PAD_R}" y1="{mid}" y2="{mid}" class="axis"/>'
               f'<text x="{W - PAD_R + 14}" y="{mid + 4}" class="tag">Mood</text>')
    bw = max((W - PAD_R - 6) / n - 2, 1.5)
    for i in range(n):
        since = ends[i - 1] if i else ends[i] - 1
        inside = val[(when > since) & (when <= ends[i])]
        mood = float(inside.sum() / (len(inside) + 2)) if len(inside) else 0.0
        h = min(abs(mood) * 34, 22)
        if h >= 0.5:
            top = mid - h if mood > 0 else mid
            out.append(f'<rect x="{x(i) - bw / 2:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="1" '
                       f'fill="var(--{"bull" if mood > 0 else "bear"})"/>')
        tip = (f"{b['end'][i].tz_convert(tz):%d %b %H:%M} | {money(b['close'][i])} {row['currency']} | "
               f"{len(inside)} posts, mood {mood:+.2f}")
        step = (W - PAD_R - 6) / n
        out.append(f'<rect class="hit" x="{x(i) - step / 2:.1f}" y="0" width="{step:.1f}" height="{H + 58}" data-tip="{tip}"/>')
    return "".join(out) + "</svg>"


def _advantage_svg(oos: pd.DataFrame) -> str:
    """Running error saved versus the no-change forecast. Above zero is better than no change."""
    if len(oos) < 30:
        return ""
    base = oos["y_std"] ** 2
    per = pd.DataFrame({k: base - (oos["y_std"] - oos[f"z_{k}"]) ** 2 for k in ("price", "full")})
    path = per.groupby(oos["end"]).sum().cumsum() / base.sum() * 100
    lo, hi = min(path.min().min(), 0), max(path.max().max(), 0)
    span = max(hi - lo, 0.2)
    lo, hi = lo - span * 0.1, hi + span * 0.1
    w, h, r, left = 900, 220, 150, 48
    x = lambda i: left + i * (w - r - left) / max(len(path) - 1, 1)
    y = lambda v: 10 + (hi - v) / (hi - lo) * (h - 20)
    out = [f'<svg class="plot" viewBox="0 0 {w} {h + 20}" role="img" aria-label="Cumulative error saved versus no-change">']
    for v in np.linspace(lo + span * 0.1, hi - span * 0.1, 3):
        out.append(f'<line x1="{left}" x2="{w - r}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                   f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end" class="tick">{v:+.1f}%</text>')
    out.append(f'<line x1="{left}" x2="{w - r}" y1="{y(0):.1f}" y2="{y(0):.1f}" class="axis"/>')
    ends = sorted(((y(path[k].iloc[-1]), k) for k in path), key=lambda t: t[0])
    if abs(ends[0][0] - ends[1][0]) < 15:
        c = (ends[0][0] + ends[1][0]) / 2
        ends = [(c - 7.5, ends[0][1]), (c + 7.5, ends[1][1])]
    for ty, k in ends:
        color, name = ("var(--price)", "Price + sentiment") if k == "full" else ("var(--muted)", "Price only")
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(path[k]))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>'
                   f'<text x="{w - r + 8}" y="{ty + 4:.1f}" class="tag">{name}</text>')
    stamps = path.index
    for i in sorted({0, len(path) // 2, len(path) - 1}):
        anchor = "start" if i == 0 else "end" if i == len(path) - 1 else "middle"
        out.append(f'<text x="{x(i):.1f}" y="{h + 14}" text-anchor="{anchor}" class="tick">{stamps[i]:%d %b %H:%M}</text>')
    step = (w - r - left) / len(path)
    for i, t in enumerate(stamps):
        out.append(f'<rect class="hit" x="{x(i) - step / 2:.1f}" y="0" width="{step:.1f}" height="{h}" data-tip="{t:%d %b %H:%M} UTC | '
                   f'price only {path["price"].iloc[i]:+.2f}% | with sentiment {path["full"].iloc[i]:+.2f}%"/>')
    return "".join(out) + "</svg>"


def verdict(result) -> tuple[str, str]:
    if not len(result.metrics):
        return "Not enough data to score the model", \
            "Too few price bars had full social coverage. Treat every forecast below as unvalidated."
    m = result.metrics.set_index("model")
    full, price, p = m.loc["full"], m.loc["price"], result.permutation_p
    gain = full["skill"] - price["skill"]
    if gain > 0 and p < 0.05 and full["skill"] > 0:
        head = "Sentiment improved the forecasts in this window"
    elif gain > 0:
        head = "Sentiment helped slightly, but not beyond chance"
    else:
        head = "Sentiment did not improve the forecasts in this window"
    side = "beat" if full["skill"] > 0 else "did not beat"
    body = (f"Over {int(full['n'])} out-of-sample forecasts the full model {side} a no-change forecast "
            f"(squared error {abs(full['skill']):.1%} {'lower' if full['skill'] > 0 else 'higher'}). "
            f"It called direction correctly {full['hit']:.0%} of the time (95% interval {full['hit_lo']:.0%} to "
            f"{full['hit_hi']:.0%}). Time-shifted sentiment did at least as well in "
            f"{'under 1%' if p < 0.01 else format(p, '.0%')} of reruns.")
    return head, body


def render(path: Path, *, cfg, rows, result, bars, posts, coverage, info, now, synthetic, book) -> None:
    env = Environment(loader=FileSystemLoader(Path(__file__).parent), autoescape=True)
    env.filters |= {"money": money}
    exchanges = []
    for ex, spec in cfg["exchanges"].items():
        mine = sorted((r for r in rows if r["exchange"] == ex), key=lambda r: -r["mentions"])
        top = max([r["mentions"] for r in mine] + [1])
        for r in mine:
            r["bar"] = 100 * r["mentions"] / top
            r["svg"] = _price_svg(cfg, r, bars, posts, now)
            r["target_local"] = r["target_time"].tz_convert(spec["timezone"]).strftime("%a %d %b %H:%M")
            r["price_local"] = r["price_time"].tz_convert(spec["timezone"]).strftime("%a %d %b %H:%M")
        cov = []
        for a in cfg.by_exchange(ex):
            for c in coverage[coverage["ticker"] == a.ticker].itertuples():
                n = int(((posts["ticker"] == a.ticker) & (posts["source"] == c.source)).sum())
                share = (now - c.start) / pd.Timedelta(days=cfg["window_days"])
                cov.append({"name": a.name, "source": c.source, "n": n, "share": min(share, 1),
                            "since": c.start.strftime("%d %b %H:%M")})
            known = set(coverage.loc[coverage["ticker"] == a.ticker, "source"])
            for source in (s for s in spec["sources"] if s not in known):
                n = int(((posts["ticker"] == a.ticker) & (posts["source"] == source)).sum())
                cov.append({"name": a.name, "source": source, "n": n, "share": 0, "since": "partial sample" if n and source == "lihkg" else "no usable data"})
        exchanges.append({"name": ex, "tz": spec["timezone"], "rows": mine, "coverage": cov})
    done = book[book["actual"].notna()] if len(book) else book
    head, body = verdict(result)
    head = f"Demo: {head[0].lower()}{head[1:]}" if synthetic else head
    html = env.get_template("report.html.j2").render(
        exchanges=exchanges, head=head, body=body, now=now, synthetic=synthetic, info=info, cfg=cfg,
        metrics=result.metrics.to_dict("records"), advantage=_advantage_svg(result.oos), perm=result.permutation_p,
        cover=result.interval_coverage, social_n=int((posts["kind"] == "social").sum()),
        news_n=int((posts["kind"] == "news").sum()), checked=done.tail(20).to_dict("records"),
        isnan=lambda v: v is None or v != v)
    path.write_text(html, encoding="utf-8")
