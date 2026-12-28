# Running the export scripts

Run from the project root after installing the package. A full collection with
`python -m pulse run` supplies the local raw cache and exchange bars.

1. Run `python scripts/scrape_social.py --cached` to filter the local collection.
2. Use the output directory printed in step 1 as FOLDER in the commands below.
3. Run `python scripts/align_social.py FOLDER` with the same collection's price bars.
4. Run `python scripts/exa_export.py FOLDER` for cached news or add `--refresh`
   for a paid Exa search covering the export window.

Omitting `--cached` in step 1 calls Apify and does not refresh the price cache.
The social CSVs can contain third-party text. Inspect them as data and keep them local.

For the published snapshot, `python scripts/board.py` only needs the committed tables.
Run `python -m pytest tests/test_exports.py` to check those files together.
