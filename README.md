# HKEX and KRX crowd sentiment to n+1 price forecast

[Download the replay dashboard](https://raw.githubusercontent.com/lakssshhh/hk-kr-sentiment-n1/main/outputs/replay/market_board.html) | [Source audit](outputs/replay/source_audit.csv) | [Historical checks](outputs/replay/historical_checks.csv) | [Original forecasts](outputs/predictions.csv)

Scrapes ten days of retail investor posts and news for five Hong Kong and five Korean stocks, measures the mood,
and forecasts each stock's price at the end of the next 60-minute exchange bar. Every forecast is compared with
the simplest rival, "the price will not change", on bars the model has never seen.

## Results and limitations

The December 28 historical replay recovered three LIHKG threads from partial Apify searches.
Telegram and LIHKG overlapped in 12 of 70 Hong Kong test forecasts, six each for Tencent
and Alibaba. Naver and Telegram overlapped in 12 of 100 Korean forecasts. The [thread list](outputs/replay/threads.csv)
also includes BYD. Coverage was sparse and varied by ticker. The replay assumes posts became
available five minutes after publication even when retrieved later.

Across 170 walk-forward forecasts, mean absolute percentage error was 0.638% with sentiment
and 0.603% for an unchanged price. Direction was correct on 78 of 160 non-flat moves (48.75%).
The model did not beat the baseline.

### December 28 forward check

All ten December 25 forecasts were checked against the first hourly close on December 28
(02:30 UTC for HKEX and 01:00 UTC for KRX). The [ledger](outputs/predictions.csv) retains
the original predictions. Actuals come from the last Yahoo 30-minute bar in each hour.

| Exchange | Correct direction | Model MAPE | Unchanged price MAPE |
| --- | ---: | ---: | ---: |
| HKEX | 5/5 | 2.25% | 2.91% |
| KRX | 2/5 | 3.15% | 3.05% |
| Overall | 7/10 | 2.70% | 2.98% |

Only four actuals fell inside the nominal 80% intervals. One session is too small to
establish a forecasting advantage. The detailed HTML reports preserve the earlier analysis.
Use the [dashboard](outputs/replay/market_board.html) for verified prices.

The original snapshot below predates recovery and excludes LIHKG because of HTTP 429 errors.

## December 25 assessment

Open [the interactive market board](outputs/market_board.html) locally. Each exchange has separate
sort controls. The [ticker table](outputs/market_board.csv) uses the first prediction written
to the ledger for each target. The detailed report and tickers.csv show a subsequent refit,
which can change positions. For example, the first SK hynix forecast was FLAT.
The [historical checks](outputs/historical_checks.csv) compare 170 held-out forecasts with observed prices.

With dependencies installed, run `python scripts/board.py` to rebuild the December snapshot from
the supplied CSVs without keys. Run `python scripts/check_targets.py` to rebuild both
dashboards and fetch any missing target prices. The archive omits the
private cache. A fresh scrape uses your own APIFY_TOKEN and EXA_API_KEY in .env and can incur
provider charges. Tavily is unused. Actor identifiers are listed below and in config.yaml.

## Original December 25 source coverage

Run `python -m pulse audit` after analysis. It reads the exported held-out forecasts and exits with
code 1 if any exchange lacks two distinct social platforms or news across its test period.
A platform counts only when a dated post was inside an eligible feature window. Multiple Telegram
channels count once. The separate two_source_forecasts column counts bars with both platforms at once.

| Exchange | Held-out forecasts | Social platforms | Both together | With news |
| --- | ---: | --- | ---: | ---: |
| HKEX | 70 | Telegram | 0 | 64 |
| KRX | 100 | Naver, Telegram | 12 | 100 |

The original run fails the exchange-level requirement for HKEX. For a fresh collection, run
`python -m pulse run` with provider credentials, then repeat the audit. The archive excludes
private caches and credentials. Cached replay and single-source retries require a local collection.
The included CSVs support the audit without API access.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                   # add APIFY_TOKEN and EXA_API_KEY

python -m pulse demo        # offline, no keys, synthetic data
python -m pulse estimate    # worst-case scraping cost
python -m pulse check       # tests keys, actors, Telegram channels and prices
python -m pulse run         # scrape, score, validate, forecast, report
python -m pulse verify      # after the target bars finish: forecast against actual price
```

Open `outputs/report.html`. `python -m pulse run --cached` repeats the analysis without paying to scrape again.
`python -m pulse run --only lihkg` scrapes one source again for the same ten days and merges it into the last collection.
If the source is blocked, the saved collection stays as it was. `outputs/demo/` is synthetic data, not a result.

## Where each requirement is met

| Brief | Here |
| --- | --- |
| Two social sources per exchange, via Apify | HKEX: LIHKG and Telegram. KRX: Naver Finance and Telegram |
| News | Exa, two queries per stock (English and local language) |
| Five assets per exchange, ten days | `config.yaml` |
| Ticker, cashtag and keyword matching | `config.py`, with exclusions such as KakaoTalk for Kakao |
| UTC alignment with price bars | `prices.py`, using the official exchange calendars |
| Engagement and follower counts | `schema.py` (see the table below for what each source exposes) |
| Price, sentiment, direction, position, support, resistance | `summary.py`, `levels.py` |
| Visual report sorted by mentions, sentiment or direction | `outputs/report.html` |
| Predict n+1 and check it | Walk-forward test in `model.py`, live forward test in `ledger.py` |

| Actor | Used for | Views | Likes | Reposts | Followers |
| --- | --- | --- | --- | --- | --- |
| `hgservices/naver-stock-discussion-scraper` | Naver boards | yes | yes | not exposed | not exposed |
| `claude_code_reviewer/lihkg-scraper-en` | LIHKG threads and replies | not exposed | yes | not exposed | not exposed |
| `innolabs/telegram-scraper` | Telegram channels | yes | reactions | not exposed | channel subscribers |

Fields a source does not expose stay empty. They are never filled with zero.
Run IDs, dataset IDs and exact inputs of each run are saved in `outputs/manifest.json`.

## How the forecast works

1. **Price model.** A ridge regression learns from about two months of 60-minute bars.
2. **Sentiment model.** A second, heavily restrained ridge regression learns what mood adds to the price model's
   out-of-sample errors. Ten days of text is too little to learn price behaviour and sentiment together, and this
   split shows exactly what the text is worth.
3. **Range.** The 80% range comes from the model's own past out-of-sample errors.

Sentiment uses four numbers per bar: recent social mood, whether it is rising, how unusual the posting volume is for
that stock, and news mood. Text is scored by a built-in Cantonese, Chinese, Korean and English lexicon, or by an LLM
if `LLM_API_KEY` and `LLM_MODEL` are set.

## How it avoids fooling itself

- **Walk-forward.** Each day is forecast by a model trained only on labels already known at that day's first forecast.
- **Likes and views stay out of the model.** They are read when the scraper runs, so they reveal which posts became
  popular later. They only weight the mood shown in the report.
- **Date-only news waits.** Exa marks undated-hour articles as 00:00 UTC. They become usable when that day ends.
- **Caps are not silence.** If a scraper hits its limit or spending ceiling, bars it did not reach are marked "not
  covered", not "nobody posted".
- **The Korean close.** Yahoo's intraday feed for the KRX stops at 15:00. The 15:00 to 15:30 bar is rebuilt from the
  official daily close, so overnight moves have labels and forecasts can be checked.
- **Calendars.** Lunch breaks, half days and holidays are handled, so n+1 on 24 December is not Christmas Day.
- **Shuffle test.** Sentiment is shifted in time and the model refitted 200 times. Real sentiment has to beat that.
- **Forecasts are locked.** `predictions.csv` keeps the first forecast for each bar and refuses late ones. The live report
  was rebuilt after a coverage fix, so its forecasts differ slightly from the locked ones, which are the ones checked.

`python scripts/calibrate.py` checks the whole pipeline on synthetic markets with a known answer:

| Planted effect of mood | Runs where the pipeline claimed an effect | Coverage of the 80% range |
| --- | --- | --- |
| None | 0 of 8 | 80% |
| Moderate | 5 of 8 | 80% |
| Strong | 7 of 8 | 80% |

## Extras

- **Crowd position:** what authors say they did, separate from the model's own position.
- **Crowd levels:** prices that at least two authors quote as a target or support, including Korean forms like 85,000 won.
- **Watch flags:** mood against price, news against crowd, and Naver's verified holders against everyone else.

## Limits

- Ten days is a small sample. A good or bad score here is weak evidence about next month.
- Busy Naver boards can fill the post cap within hours. The report shows how much of the window was covered. Raise
  `max_posts_per_stock` for more history, at a higher cost. The defaults keep one run under Apify's free $5 a month.
- Prices arrive 20 minutes late. A run in the first 20 minutes after a bar ends forecasts a bar that is already over;
  the pipeline warns and does not record it.
- Telegram channels are mostly news relays, so they carry less personal opinion than forums.
- LIHKG replies are a sample: up to 12 from up to 5 threads per stock, chosen evenly over time. Searches run one keyword at
  a time with a pause, because LIHKG rejects bursts. Few threads there name these stocks, so expect low counts.
- The lexicon misses sarcasm. The LLM option should handle it better.
- LONG or SHORT appears only if the forecast move exceeds an assumed 25 bps cost. It says nothing about whether the model
  has skill: check "Does it work?" in the report first.

Research only, not investment advice.

## Checking forecasts from a price export

If Yahoo is unavailable, run `python -m pulse verify --bars closes.csv` and then
`python scripts/board.py`. Use columns `ticker,end,close`. Match the ledger ticker
and target_time exactly by instant, including a timezone such as +00:00.
Supply observed unadjusted closing prices in local currency for completed bars.
Only matching rows update the ledger. An updated close replaces any prior observation.

## December 28 recovery

Open [the replay dashboard](outputs/replay/market_board.html) and [source audit](outputs/replay/source_audit.csv).
Three distinct LIHKG threads yielded four ticker matches across Tencent, Alibaba and BYD.
These are partial search results. Only bars already eligible through complete streams can use them.
The replay assumes publication plus five minutes, although retrieval happened later.
Both platforms contributed together to 12 of 70 HKEX and 12 of 100 KRX held-out bars.
The first recorded forecasts remain unchanged. See outputs/replay/threads.csv for links.
Run python scripts/replay.py with the original private data/latest and data/raw folders to rebuild.

On a connected machine run python scripts/check_targets.py from the project root.
It reads the final half-hour close of each outstanding December 28 first-hour bar,
updates both boards and exits with an error if any prices remain missing.
