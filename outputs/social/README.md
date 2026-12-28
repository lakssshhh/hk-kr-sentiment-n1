# Social and news exports

The December 27 export filters the December 25 cache to December 17?27 UTC.
It contains no newly scraped data after the cache cutoff. The market board uses
the original ten days ending December 25, so its totals differ.

- coverage.csv counts post?ticker pairs. A single post can match more than one ticker.
- alignment_counts.csv separates observed closes from scheduled bars awaiting prices.
- exa/articles.csv lists headline matches. A URL can occur for multiple stocks.
- exa/latest.csv keeps up to three matches per stock.
- exa/bars.csv averages available headline scores over 72 hours and social scores over 24 hours.
  The window flags indicate whether the requested lookback starts within the export.
  They do not certify completeness of a provider's coverage.

Raw posts stay local. The alignment script separates Telegram reactions from Naver likes
and Telegram channel subscribers from individual followers. Missing repost counts stay blank.
