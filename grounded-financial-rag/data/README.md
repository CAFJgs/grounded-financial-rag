# Data

**The data files are not included in this repository.** They were provided as part of an academic case study and
are not an official or public dataset. The pipeline expects the four files below in this folder; any data with the
same columns can be used instead (SEC filings are public on [EDGAR](https://www.sec.gov/edgar/search/); news and
prices can be collected from a news API and a market-data provider of your choice, subject to their terms).

| File | Rows | Content | Use |
|---|---|---|---|
| `global_news.csv` | 760 | news articles, 17–22 Apr 2026, 137 outlets | indexed, one document per article |
| `stock_price_details.csv` | 2,986 | daily OHLCV, 23 instruments, 23 Oct 2025 – 23 Apr 2026 | indexed, one document per instrument and day; price analytics |
| `sec_filings_10k.txt` | 27 filings | 13 annual (10-K) and 14 quarterly (10-Q) reports of 7 companies, plain text | chunked and indexed |
| `golden_benchmark_dataset.csv` | 20 | reference questions with answers and contexts | evaluation only, never indexed |

## Columns

**global_news.csv**

| Column | Description |
|---|---|
| `title` | headline |
| `description` | short summary (10 missing) |
| `content` | first ~200 characters of the body, followed by a truncation marker `[+N chars]` |
| `source` | outlet name |
| `url` | article link |
| `published_at` | publication timestamp (UTC) |
| `query` | search topic used to collect the article (9 topics) |

**stock_price_details.csv**

| Column | Description |
|---|---|
| `Date` | trading date |
| `ticker`, `name` | instrument identifier and name (US, Asian and European equities, index ETFs, crypto, FX, commodity futures) |
| `Open`, `High`, `Low`, `Close` | prices in the instrument's own currency (no currency column) |
| `Volume` | traded volume (zero for FX rows) |

**sec_filings_10k.txt** — filings separated by the line `--- END OF FILING ---`. Each filing starts with XBRL
tags (18.6% of all characters) followed by the report text with HTML entities. Companies: Apple, Amazon, Alphabet,
Microsoft, Tesla, IBM, Goldman Sachs (the three Goldman Sachs files are cut at 500,000 characters). The pipeline
reads company, form type and period end from each filing.

**golden_benchmark_dataset.csv**

| Column | Description |
|---|---|
| `question` | question in natural language |
| `response` | reference answer |
| `context` | reference passages, tagged `[Source n]` (43 of 73 passages are repeats) |
| `source_hint` | topic (Apple, Tencent, USDJPY, oil, ...) |
| `supporting_sources` | file the answer comes from (10 filings, 7 news, 3 prices) |

## Known quality issues

See the data-quality register at the end of `notebooks/01_eda.ipynb`.
