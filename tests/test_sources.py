"""Parsers, checked against the field names each actor documents. No network."""
import pandas as pd
import pytest

from pulse import costs
from pulse.schema import tidy, to_frame
from pulse.sources import exa, lihkg, naver, telegram
from pulse.sources.apify import Apify, ApifyError, Items

START = pd.Timestamp("2026-12-13", tz="UTC")
END = pd.Timestamp("2026-12-23", tz="UTC")


def asset(cfg, ticker):
    return next(a for a in cfg.assets if a.ticker == ticker)


@pytest.mark.parametrize("ticker,text,expected", [
    ("0700.HK", "騰訊今日點睇", True), ("0700.HK", "成交700億", False), ("0700.HK", "$700 買入", True),
    ("0700.HK", "00700 升", True), ("0700.HK", "騰訊新聞報道", False), ("9988.HK", "去阿里山玩", False),
    ("1211.HK", "比亞迪電子業績", False), ("1211.HK", "BYD sales", True), ("9988.HK", "9988蚊", False),
    ("035720.KS", "카카오톡 오픈채팅방 입장", False), ("035720.KS", "카카오 급등", True),
    ("005930.KS", "005930 매수", True),
])
def test_mentions(cfg, ticker, text, expected):
    assert asset(cfg, ticker).mentioned_in(text) is expected


def naver_post(i, **kw):
    return {"type": "post", "stockCode": "005930", "postId": str(i), "title": f"제목 {i}", "text": "내용",
            "writtenAt": f"2026-12-20T15:{i:02d}:00+09:00", "author": "GOODTIME", "isHolderVerified": True,
            "views": 30, "likes": 1, "dislikes": 0, "postType": "normal", "isCleanbotPassed": True, **kw}


def test_naver_utc_filters_and_missing_fields(cfg):
    items = [naver_post(1), naver_post(2, postType="itemNewsPrice"), naver_post(3, isCleanbotPassed=False)]
    rows, _ = naver.parse(items, [asset(cfg, "005930.KS")], START, cap=300)
    df = to_frame(rows)
    assert len(df) == 1
    assert df["ts"][0] == pd.Timestamp("2026-12-20 06:01", tz="UTC")
    assert "GOODTIME" not in df["author"][0]
    assert pd.isna(df["author_followers"][0]) and pd.isna(df["reposts"][0])


def test_naver_cap_shortens_coverage_and_errors_remove_it(cfg):
    a = asset(cfg, "005930.KS")
    _, full = naver.parse([naver_post(1), naver_post(2)], [a], START, cap=300)
    _, capped = naver.parse([naver_post(1), naver_post(2)], [a], START, cap=2)
    _, failed = naver.parse([{"type": "notice", "code": "source_error", "input": "005930"}], [a], START, cap=2)
    assert full[0]["start"] == START
    assert capped[0]["start"] == pd.Timestamp("2026-12-20 06:01", tz="UTC")
    assert failed == []


def test_unreached_or_cut_off_stocks_are_not_called_quiet(cfg):
    a, b = asset(cfg, "005930.KS"), asset(cfg, "000660.KS")
    items = Items([naver_post(1)])
    items.complete = False  # the run hit its spending ceiling before the second stock
    _, cov = naver.parse(items, [a, b], START, cap=300)
    assert [(c["ticker"], c["start"]) for c in cov] == [("005930.KS", pd.Timestamp("2026-12-20 06:01", tz="UTC"))]
    _, quiet = naver.parse([{"type": "notice", "code": "no_results", "input": "000660"}], [b], START, cap=300)
    assert quiet[0]["start"] == START


def test_costs_fit_the_free_plan_and_bare_numbers_are_not_searched(cfg):
    total = sum(costs.worst_case(cfg, ex, s) for ex, spec in cfg["exchanges"].items() for s in spec["sources"])
    assert total < 5
    words = telegram.keywords(asset(cfg, "0700.HK"))
    assert "700" not in words and "0700" in words
    assert all(asset(cfg, "0700.HK").mentioned_in(f" {w} ") for w in words)


def test_telegram_followers_digest_and_multi_ticker(cfg):
    items = [{"type": "channel", "username": "Chan", "subscribers": 58000},
             {"type": "message", "id": 1, "channelUsername": "chan", "date": "2026-12-20T01:00:00.000Z",
              "text": "삼성전자, SK하이닉스 강세", "views": 900, "totalReactions": 4},
             {"type": "message", "id": 2, "channelUsername": "chan", "date": "2026-12-20T02:00:00.000Z",
              "text": "삼성전자 SK하이닉스 현대차 카카오 셀트리온 시황"}]
    rows, cov = telegram.parse(items, cfg.by_exchange("KRX"), START, cap=300)
    assert {r["ticker"] for r in rows} == {"005930.KS", "000660.KS"}
    assert rows[0]["author_followers"] == 58000 and len(cov) == 5


class FakeClient:
    """Answers searches with the matching threads, and thread runs with `opened`."""

    def __init__(self, found, opened=(), blocked=()):
        self.found, self.opened, self.blocked, self.inputs = found, list(opened), blocked, []

    def run(self, actor, run_input, **kw):
        self.inputs.append(run_input)
        if run_input["mode"] == "thread":
            return self.opened
        items = Items(t for t in self.found if t["source_query"] in run_input["keywords"])
        items.complete = not set(run_input["keywords"]) & set(self.blocked)
        return items


def test_lihkg_search_then_replies(cfg):
    thread = {"thread_id": "9", "title": "騰訊仲升唔升", "own_text": "睇好", "category": "財經台", "source_query": "騰訊",
              "created_at": "2026-12-20T03:00:00.000Z", "like_count": 5, "reply_count": 8, "author": "x"}
    noise = {**thread, "thread_id": "10", "title": "小米手機好用嗎", "own_text": "顏色", "category": "手機台", "source_query": "小米"}
    reply = {"reply_id": "r1", "thread_id": "9", "own_text": "已買入", "created_at": "2026-12-20T04:00:00.000Z"}
    client = FakeClient([thread, noise], [thread, reply])
    rows, cov = lihkg.collect(client, cfg, "HKEX", START)
    assert {r["id"] for r in rows} == {"9", "r1"} and {r["ticker"] for r in rows} == {"0700.HK"}
    assert client.inputs[-1]["threadIds"] == ["9"] and len(cov) == 5


def test_lihkg_blocked_or_empty_search_is_not_called_quiet(cfg):
    assert lihkg.collect(FakeClient([]), cfg, "HKEX", START) == ([], [])
    thread = {"thread_id": "9", "title": "騰訊仲升唔升", "own_text": "睇好", "category": "財經台", "source_query": "騰訊",
              "created_at": "2026-12-20T03:00:00.000Z"}
    rows, cov = lihkg.collect(FakeClient([thread], blocked=["騰訊"]), cfg, "HKEX", START)
    assert len(rows) == 1 and {c["ticker"] for c in cov} == {"9988.HK", "3690.HK", "1810.HK", "1211.HK"}


def test_lihkg_topic_filter_keeps_company_news_and_honours_exclusions(cfg):
    assert lihkg.on_topic({"title": "阿里和騰訊有意向Intel採購AI晶片", "category": "時事台"}, asset(cfg, "9988.HK"))
    assert not lihkg.on_topic({"title": "阿里山日出升起", "category": "旅遊台"}, asset(cfg, "9988.HK"))
    assert not lihkg.on_topic({"title": "小米賣電話咁有誠意", "category": "手機台"}, asset(cfg, "1810.HK"))


def test_lihkg_retry_reaches_the_window_start_and_skips_later_threads(cfg):
    start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=11.5)
    end = start + pd.Timedelta(days=10)
    thread = {"title": "騰訊仲升唔升", "category": "財經台", "source_query": "騰訊"}
    found = [{**thread, "thread_id": "1", "created_at": (end - pd.Timedelta(hours=1)).isoformat()},
             {**thread, "thread_id": "2", "created_at": (end + pd.Timedelta(hours=1)).isoformat()}]
    client = FakeClient(found, [])
    rows, _ = lihkg.collect(client, cfg, "HKEX", start, end=end)
    assert client.inputs[0]["dateFrom"] == "12d"
    assert [r["id"] for r in rows] == ["1"] and client.inputs[-1]["threadIds"] == ["1"]


def test_lihkg_sample_is_spread_over_time_not_by_popularity():
    threads = [{"thread_id": i, "created_at": f"2026-12-{10 + i}", "reply_count": 99 if i == 1 else 0} for i in range(9)]
    assert [t["thread_id"] for t in lihkg.pick(threads, 3)] == [0, 4, 8]


def test_exa_date_only_article_is_not_known_until_the_day_ends():
    _, usable = exa.known_at("2026-12-22T00:00:00.000Z", "Asia/Hong_Kong")
    assert usable == pd.Timestamp("2026-12-22 16:00", tz="UTC")
    assert exa.known_at("2026-12-22T03:15:00.000Z", "Asia/Hong_Kong")[1] is None


def test_tidy_window_latency_and_spam():
    def row(i, ts, text):
        return {"id": i, "kind": "social", "source": "naver", "ticker": "T", "ts": ts, "text": text}
    spam = "지금 바로 입장하세요 무료 추천주 공개"
    df = tidy(to_frame([row(1, "2026-12-20T00:00:00Z", spam), row(2, "2026-12-21T00:00:00Z", spam),
                        row(3, "2026-12-01T00:00:00Z", "old post"), row(4, None, "undated")]), START, END, 5)
    assert list(df["id"]) == [1]
    assert df["available_at"][0] - df["ts"][0] == pd.Timedelta(minutes=5)


class Reply:
    def __init__(self, code, data):
        self.status_code, self._data, self.text = code, data, str(data)

    def json(self):
        return self._data


class Session:
    def __init__(self, replies):
        self.replies, self.calls, self.headers = replies, [], {}

    def request(self, method, url, **kw):
        self.calls.append((method, url, kw))
        return self.replies.pop(0)


def test_apify_run_waits_pages_and_logs(tmp_path):
    run = {"id": "R", "defaultDatasetId": "D", "status": "RUNNING"}
    s = Session([Reply(201, {"data": run}), Reply(200, {"data": {**run, "status": "SUCCEEDED"}}),
                 Reply(200, [{"a": 1}] * 1000), Reply(200, [{"a": 2}])])
    client = Apify("secret-token", tmp_path, session=s)
    items = client.run("me/actor", {"q": 1}, source="naver", exchange="KRX", max_usd=1.5)
    assert len(items) == 1001 and client.manifest[0]["run_id"] == "R"
    assert s.calls[0][1].endswith("/acts/me~actor/runs") and s.calls[0][2]["params"] == {"maxTotalChargeUsd": 1.5}
    assert not any("secret-token" in url for _, url, _ in s.calls)
    assert "secret-token" not in str(client.manifest)
    assert items.complete


def test_apify_run_that_reached_its_ceiling_is_incomplete(tmp_path):
    run = {"id": "R", "defaultDatasetId": "D", "status": "SUCCEEDED", "usageTotalUsd": 1.0}
    s = Session([Reply(201, {"data": run}), Reply(200, [{"a": 1}])])
    assert not Apify("t", tmp_path, session=s).run("a/b", {}, source="x", exchange="y", max_usd=1).complete


@pytest.mark.parametrize("message,complete", [
    ("0 items: 10 request(s) failed after retries (site block, rate limit or server error). "
     "This is NOT an empty result - retry later", False),
    ("Done. 40 items, 2 request(s) failed", False), ("Done. 40 items, 0 request(s) failed", True),
    ("Done: 229 items, 0 duplicates", True), (None, True),
])
def test_apify_succeeded_run_with_failed_requests_is_incomplete(tmp_path, message, complete):
    run = {"id": "R", "defaultDatasetId": "D", "status": "SUCCEEDED", "statusMessage": message}
    client = Apify("t", tmp_path, session=Session([Reply(201, {"data": run}), Reply(200, [])]))
    assert client.run("a/b", {}, source="x", exchange="y", max_usd=1).complete is complete
    assert client.manifest[0]["complete"] is complete


def test_apify_reports_errors(tmp_path):
    with pytest.raises(ApifyError, match="401"):
        Apify("bad", tmp_path, session=Session([Reply(401, "no")])).run("a/b", {}, source="x", exchange="y", max_usd=1)
