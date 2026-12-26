# HKEX and KRX crowd sentiment to n+1 price forecast

Scrapes ten days of retail investor posts and news for five Hong Kong and five Korean stocks, measures the mood,
and forecasts each stock's price at the end of the next 60-minute exchange bar. Every forecast is compared with
the simplest rival, "the price will not change", on bars the model has never seen.

**Status:** the model and report are tested offline on synthetic data, and the price step is checked against real Yahoo
data for all ten stocks. The first live run, collected on 25 December 2026, is in `outputs/`.

**Live result:** over 170 out-of-sample forecasts, sentiment did not help. The full model called direction correctly 49%
of the time and its squared error was 1.5% worse than "no change". The 80% range held the real price 71% of the time.

**Known gap:** LIHKG blocked or rate-limited the scraper on 25 and 26 December (HTTP 429), so this run has no LIHKG posts
and Hong Kong rests on Telegram and news alone. The report marks LIHKG "no usable data". To try again, see below.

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
| Two social sources per exchange, via Apify | HKEX: LIHKG and Telegram. KRX: Naver 종목토론실 and Telegram |
| News | Exa, two queries per stock (English and local language) |
| Five assets per exchange, ten days | `config.yaml` |
| Ticker, cashtag and keyword matching | `config.py`, with exclusions such as 카카오톡 (the app) for Kakao |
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

- **Crowd position:** what authors say they did (買入, 沽清, 매수했음, 손절), separate from the model's own position.
- **Crowd levels:** prices that at least two authors quote as a target or support, including Korean forms like 8만5천.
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
