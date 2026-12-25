# Grounded Financial RAG

**A retrieval-augmented assistant that answers broker questions from news, prices and SEC filings with a cited source
for every claim, evaluated with an LLM judge, bootstrap intervals and a hand-labelled fact check.**

[Presentation (PDF)](reports/presentation.pdf) · [01 Exploratory analysis](notebooks/01_eda.ipynb) ·
[02 RAG evaluation](notebooks/02_rag_evaluation.ipynb) · [Metrics](reports/metrics.json)

---

## TL;DR

* Built a RAG pipeline over **12.7k documents**: 760 news articles, 2,986 daily prices (23 instruments) and 27 SEC
  10-K / 10-Q filings, with OpenAI embeddings, a local Chroma store, `gpt-4o-mini` answers and a `gpt-4o` judge.
* Answers are **faithful** (0.86–0.90 on the benchmark): the assistant cites sources and says when data is missing.
* The best configuration, Context-heavy retrieval (k = 10), scores **0.811**, but its gain over the baseline
  (+0.015, 95% CI 0.000 to +0.033) is the size of run-to-run noise. **No setting is clearly better.**
* Faithful is not the same as correct: on five realistic broker questions the answers contain only **38–43% of the
  facts a broker needs**. The misses are retrieval misses, not hallucinations.
* The fixes are in retrieval, not in the prompt: GEPA prompt optimisation found no better prompt, while **metadata
  filters** raise the share of passages from the right 10-Q from 10% to 100% and a **price-analytics tool** answers
  every trend question the assistant missed.

## Problem

Equity brokers have about two hours before market open to absorb overnight news, price moves and long regulatory
filings, and typically read a small fraction of it. When a client asks why, they need an answer backed by a source.
The goal is a proof of concept: plain-English questions in, grounded and cited answers out, with an honest measure of
how often those answers are right.

## Approach

```
news.csv ─┐  enrich rows with ticker, date, headline                ┌─ retrieve top-k passages (cosine)
prices.csv ├─ decode HTML, chunk filings 1,000 / 150 ─ embed ─ Chroma ┤
filings.txt┘  (company, form, period kept as metadata)               └─ gpt-4o-mini + grounding prompt ─ cited answer
                                                                             │
                     20 reference questions: 12 tune (GEPA) / 8 held out ── gpt-4o judge: relevance · faithfulness · completeness
```

1. **Data preparation** (`src/pipeline.py`): one index for three sources; metadata written into the text of CSV rows;
   HTML entities decoded; filings chunked per filing so each chunk carries company, form and period.
2. **Answering**: a system prompt with seven grounding rules (context only, say what is missing, cite every claim,
   exact figures, facts vs. interpretation, no buy / sell advice, concise) and a fixed four-part answer structure.
3. **Evaluation**: DeepEval GEval judges on 8 held-out questions; 95% bootstrap intervals and paired differences;
   five broker questions scored by the judge and checked against facts computed from the data.
4. **Optimisation and tuning**: GEPA on the 12 tuning questions; three runtime configurations (k, temperature, top-p,
   answer length).
5. **Offline diagnostics** (no API): BM25 retrieval study, price analytics, error profile by question source.

## Findings

**1. No configuration is clearly better than the baseline.**

![Benchmark results](reports/figures/eval_benchmark.png)

| Approach | Relevance | Faithfulness | Completeness | Overall | 95% CI (overall) |
|---|---|---|---|---|---|
| Baseline (k=5) | 0.696 | 0.885 | 0.806 | 0.796 | 0.715 – 0.877 |
| GEPA prompt (k=5) | 0.674 | 0.881 | 0.818 | 0.791 | 0.709 – 0.872 |
| Precision (k=3) | 0.684 | 0.862 | 0.812 | 0.786 | 0.705 – 0.864 |
| Balanced (k=6) | 0.696 | 0.894 | 0.826 | 0.805 | 0.730 – 0.880 |
| **Context-heavy (k=10)** | **0.711** | **0.902** | 0.820 | **0.811** | 0.734 – 0.888 |

More context raised faithfulness (0.862 at k = 3, 0.902 at k = 10) instead of lowering it, which rejects the initial
hypothesis. The GEPA run returned the unchanged prompt, so it is effectively a second run of the baseline; the two
differ by 0.027 per question on average. All differences between approaches are within that noise.

**2. Faithful is not the same as correct.**

![Broker test cases](reports/figures/eval_broker_cases.png)

On five broker questions (latest-quarter results of three companies, sentiment this week, a CEO transition, a
Bitcoin rally, AI exposure), every answer is faithful to what it retrieved, but the answers cover only 38–43% of the
facts a broker needs: Amazon's latest 10-Q is in the index but was not retrieved; "this week" was answered with
February–March prices; no answer gives a multi-month price trend.

**3. The fixes are in retrieval.**

![Retrieval study](reports/figures/eval_retrieval_study.png)

* Writing ticker, name and date into the text of price rows turns 1 of 5 successful lookups into 5 of 5.
* A company + latest-10-Q metadata filter raises the share of top-10 passages from the right filing from 10% to 100%
  for Amazon and Alphabet.
* Chunk size (500 to 2,000 characters) does not change retrieval in a measurable way; 1,000 is kept for cost and fit.
* Every trend fact the answers missed (Amazon at a six-month high, Bitcoin about −29% since October, Alphabet +34%
  vs. Apple +5%) is a one-line computation with `price_trend`.

**4. The data limits what can be concluded.** News covers six days and is truncated to about 200 characters; 18.6%
of filing text is XBRL tagging; 43 of 73 reference passages in the benchmark are repeats; and the held-out set has no
price question. See the data-quality register in notebook 01.

## Key decisions and why

| Decision | Why | Trade-off |
|---|---|---|
| Write metadata into the text of CSV rows | the loader keeps ticker, date and headline only as metadata, so price rows could not be found | slightly longer documents |
| Chunk filings per filing, 1,000 / 150 | each chunk keeps company, form and period, enabling filters; one paragraph per chunk | chunk size showed no measurable retrieval effect |
| Rebuild the vector store empty on every run | re-indexing duplicated every document (the benchmark contexts show this pattern) | full re-embedding each run (cents, minutes) |
| `gpt-4o-mini` answers, `gpt-4o` judge | answers come from context, so a small model suffices; a stronger, different judge avoids self-grading | the judge is itself an LLM; scores vary between runs |
| Report bootstrap CIs and a replicate comparison | 8 questions are too few for point estimates to rank approaches | wider, more honest claims |
| Add a hand-labelled fact check | judge metrics measure grounding, not whether the broker got the right facts | labels by one person; evidence recorded per label |
| Keep the hand-written prompt | GEPA tested 5 rewrites, none better | a larger optimisation budget might still find gains |
| Select Context-heavy (k = 10) | highest mean, highest faithfulness, only approach that found the Bitcoin news | advantage within noise; Balanced (k = 6) is equivalent and cheaper |

## Recommendations

1. **Add metadata filters** (company, form, period) and a date resolver before retrieval: this targets the largest
   class of misses ("latest 10-Q", "this week").
2. **Route price questions to a price-analytics tool** instead of retrieving single rows; its output is exact and
   auditable.
3. **Evaluate fact coverage, not only faithfulness**, on a broker-written benchmark of 50–100 questions with known
   answers and a separate validation split for configuration choice.
4. **Keep the compliance guardrails** already in the prompt (citations, "say what is missing", no personal advice) and
   log every question and answer for review.

**Potential benefit.** Brokers could query the whole overnight feed in seconds instead of reading a fraction of it,
with a source behind every statement. The benefit depends on fixing retrieval first: today the assistant is
trustworthy in what it says but incomplete in what it finds.

## Limitations and open hypotheses

* Eight held-out questions, five on one company's filings, none on prices; the configuration was selected on the same
  questions it is reported on.
* LLM answers and judge scores come from one run (`reports/run_results/`); one baseline relevance score was recovered
  from the reported mean because the log omitted it.
* The BM25 study is a proxy for the embedding retriever, not a measurement of it.
* Fact coverage is labelled by the author with one line of evidence per label.
* Open hypotheses: stripping XBRL blocks improves retrieval of filing prose; a re-ranker narrows the gap between
  faithfulness and fact coverage; GEPA with a larger budget and a fact-coverage metric finds a better prompt.

## Repository structure

```
grounded-financial-rag/
├── README.md
├── data/README.md              data dictionary and sources (data not included)
├── notebooks/
│   ├── 01_eda.ipynb            corpus analysis, deep dives, data-quality register
│   └── 02_rag_evaluation.ipynb results, uncertainty, error profile, fact check, retrieval study
├── src/
│   ├── pipeline.py             data preparation, retrieval, generation, evaluation, CLI
│   └── plotting.py             figure style
├── reports/
│   ├── presentation.pdf
│   ├── metrics.json            single source of truth for all numbers
│   ├── figures/*.png
│   └── run_results/            frozen LLM run: per-question judge scores, broker answers, fact labels
├── requirements.txt
├── .gitignore
└── LICENSE                     MIT, code only
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the four data files in data/ (see data/README.md)

python src/pipeline.py report            # recompute reports/metrics.json (no API key needed)
python src/pipeline.py retrieval-study   # offline BM25 study
python src/pipeline.py price-trend AMZN 2026-04-16 2026-04-22
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

New LLM runs need an OpenAI key **in the environment only** (never in code or in the repository; `.env` is ignored by git):

```bash
export OPENAI_API_KEY=...            # optional: export OPENAI_BASE_URL=... for a compatible endpoint
python src/pipeline.py index
python src/pipeline.py ask "How did Amazon trade this week?" --config context_heavy
python src/pipeline.py optimize       # GEPA on the 12 tuning questions
python src/pipeline.py evaluate       # judge scores on the 8 held-out questions
```

All randomness uses seed 42. A new LLM run will differ from the frozen one by about the replicate noise (±0.03 per question).

## Disclaimer

* **Academic case, own re-implementation.** This project started as a graded case study in an AI & data-science
  program, mentioned here only as context. The code, prompts, evaluation design, analyses, figures and text in this
  repository were written by the author; no course material (problem statement, templates, starter notebooks) is
  included. The brokerage in the scenario is fictional.
* **Data not included and not official.** The dataset was provided for the case study and is not redistributed. Filings
  are public SEC documents; news and prices belong to their providers.
* **No affiliation.** The author is not affiliated with any brokerage, with the companies analysed, or with any data
  or model provider.
* **Not professional advice.** Nothing here is investment, legal or compliance advice.
* **No personal or protected attributes.** The data contains no information about individuals; errors are analysed by
  data source and company, which are not protected attributes.
* **Policy context, dated.** References to broker obligations reflect FINRA Regulatory Notice 24-09 (27 June 2024),
  as consulted in December 2026; rules may have changed since.
* **Use of AI.** An AI assistant (Claude) helped draft code and text. The author reviewed the analysis, checked every
  reported number against the data and the run logs, and is responsible for the content.

## References

* Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS.
* Agrawal, L. A. et al. (2025). GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning. arXiv:2507.19457 (ICLR 2026).
* Liu, Y. et al. (2023). G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment. EMNLP.
* Robertson, S. and Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in IR.
* Efron, B. and Tibshirani, R. (1993). An Introduction to the Bootstrap. Chapman & Hall.
* FINRA (2024). Regulatory Notice 24-09: Gen AI and Large Language Models. https://www.finra.org/rules-guidance/notices/24-09
* DeepEval documentation: https://deepeval.com/docs · Chroma: https://docs.trychroma.com · SEC EDGAR: https://www.sec.gov/edgar/search/

## Author

**Jimena Campos** · [LinkedIn](https://www.linkedin.com/in/jimena-camposf17/) · [GitHub](https://github.com/CAFJgs)
