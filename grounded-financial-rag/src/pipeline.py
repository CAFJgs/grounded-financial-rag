"""
Grounded financial RAG: data preparation, retrieval, generation, evaluation and offline analyses.

Commands (run `python src/pipeline.py --help`):

  Offline (no API key needed)
    prepare           Build the corpus and print / save corpus statistics.
    retrieval-study   Lexical (BM25) retrieval study: metadata enrichment, chunk size, metadata filters.
    price-trend       Compute returns, highs and lows for one instrument and period.
    report            Recompute reports/metrics.json from the data and the frozen run results.

  Online (needs OPENAI_API_KEY in the environment; never written to disk)
    index             Embed the corpus into a local Chroma store.
    ask               Answer one question with a named configuration.
    optimize          GEPA prompt optimization on the 12 tuning questions.
    evaluate          Score approaches on the held-out benchmark questions with an LLM judge.

Leakage controls built into the code
  * The benchmark is split once (seed 42) into 12 tuning and 8 held-out questions; nothing in
    the tuning path reads the held-out questions.
  * The vector store is rebuilt from an empty collection, so no document is indexed twice.
  * The faithfulness and completeness judges never see the expected answer.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
RUN_DIR = REPORTS_DIR / "run_results"

NEWS_FILE = "global_news.csv"
PRICES_FILE = "stock_price_details.csv"
FILINGS_FILE = "sec_filings_10k.txt"
BENCHMARK_FILE = "golden_benchmark_dataset.csv"

SEED = 42
N_TUNE = 12
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
CONTEXT_CHARS = 1200            # characters of each retrieved passage shown to the LLM

EMBEDDING_MODEL = "text-embedding-3-small"
ANSWER_MODEL = "gpt-4o-mini"
JUDGE_MODEL = "gpt-4o"

# Runtime configurations compared in the study (same index for all of them).
RAG_CONFIGS = {
    "baseline":      {"k": 5,  "temperature": 0.0, "top_p": 1.0, "max_tokens": None},
    "precision":     {"k": 3,  "temperature": 0.0, "top_p": 0.5, "max_tokens": 400},
    "balanced":      {"k": 6,  "temperature": 0.2, "top_p": 0.9, "max_tokens": 800},
    "context_heavy": {"k": 10, "temperature": 0.4, "top_p": 1.0, "max_tokens": 1200},
}

# Names used in the frozen run files -> short names used in this repository.
APPROACH_NAMES = {
    "Baseline Prompt": "Baseline (k=5)",
    "GEPA Optimized Prompt": "GEPA prompt (k=5)",
    "Config_1_Precision_Focused": "Precision (k=3)",
    "Config_2_Balanced": "Balanced (k=6)",
    "Config_3_Context_Heavy": "Context-heavy (k=10)",
}
APPROACH_ORDER = list(APPROACH_NAMES.values())
METRICS = ["Relevance", "Faithfulness", "Completeness"]

SYSTEM_PROMPT = """You are a market-intelligence assistant that helps equity brokers prepare for client calls.

Rules:
1. Use ONLY the retrieved context (financial news articles, daily price records and SEC 10-K / 10-Q filings). Do not use outside knowledge and never guess a number.
2. If the context does not contain the answer, or only part of it, say clearly what is missing.
3. Support every factual claim with its source tag, for example [Source 2], and say what the source is (news headline and date, ticker and trading date, or company filing).
4. Quote figures exactly as they appear in the context and keep their units and currencies.
5. Keep facts and interpretation apart. Label any inference as an interpretation.
6. Do not give personal investment advice or buy / sell recommendations. Present the evidence and the risks so the broker can advise the client.
7. Be concise, factual and ready to use on a client call."""

USER_PROMPT = """Answer the broker question using only the retrieved context below.

Structure the answer as follows:
- Direct answer: one or two sentences.
- Key evidence: bullet points with figures, dates and [Source n] citations.
- Risks and gaps: anything uncertain, missing or conflicting in the context.
- Client talking point: one sentence the broker can say, without a buy or sell recommendation.

Broker question:
{question}

Retrieved context:
{context}"""

JUDGE_CRITERIA = {
    "Relevance": (
        "Compare the actual output with the expected output. Score high when the actual output answers the same "
        "question and contains the key facts, figures, entities and conclusion of the expected output. Extra correct "
        "detail, citations or caveats must not be penalised. Penalise answers that are off-topic, miss the main fact, "
        "contradict the expected output, or say the information is unavailable when the expected output gives an answer."
    ),
    "Faithfulness": (
        "Check every factual claim in the actual output (numbers, dates, names, events and filing statements) against "
        "the retrieved context. Score high only if all claims are supported by the context. Penalise any claim, figure "
        "or citation that is not in the context or that contradicts it. Statements that information is missing from the "
        "context, and clearly labelled interpretations, are acceptable and must not be penalised."
    ),
    "Completeness": (
        "Given the input question and the retrieved context, judge whether the actual output addresses every part of "
        "the question; for multi-part questions, check each sub-question. Score high when every part is answered with "
        "the relevant information available in the context, or when the output explicitly states which part cannot be "
        "answered from the context. Penalise answers that ignore a sub-question, leave out important evidence that is "
        "present in the context, or stop mid-sentence."
    ),
}

# The five broker questions used for the final check (paraphrased; never used for tuning).
BROKER_CASES = {
    1: "Revenue and net income of Apple, Amazon and Alphabet in their latest 10-Q filings: which grew fastest year over year?",
    2: "Amazon this week: is the news signal bullish or bearish, and do prices support it?",
    3: "Apple after the CEO-transition news: how has the stock done and which financial risks matter?",
    4: "Bitcoin just crossed $78k: what was the trend over recent months and what drives the rally?",
    5: "AI exposure: how do Alphabet, Amazon and Apple compare on performance, AI business and news flow?",
}

# Filing prefixes and the Microsoft CIK (its filings carry no ticker prefix).
TICKERS = {"aapl": "AAPL", "amzn": "AMZN", "goog": "GOOGL", "tsla": "TSLA", "ibm": "IBM", "gs": "GS", "msft": "MSFT"}
COMPANY = {"AAPL": "Apple", "AMZN": "Amazon", "GOOGL": "Alphabet", "TSLA": "Tesla", "IBM": "IBM",
           "GS": "Goldman Sachs", "MSFT": "Microsoft"}
MSFT_CIK = "0000789019"
MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                      "September", "October", "November", "December"], 1)}


# ======================================================================================
# Data preparation
# ======================================================================================
@dataclass
class Doc:
    text: str
    metadata: dict = field(default_factory=dict)


def data_path(name: str, data_dir: Path = DATA_DIR) -> Path:
    path = Path(data_dir) / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for where the files come from.")
    return path


def load_news(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(data_path(NEWS_FILE, data_dir))
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    return df


def load_prices(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(data_path(PRICES_FILE, data_dir))
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values(["ticker", "Date"]).reset_index(drop=True)


def load_benchmark(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(data_path(BENCHMARK_FILE, data_dir))
    for col in ["question", "response", "context"]:
        df[col] = df[col].astype(str).str.strip()
    df["qid"] = [f"Q{i:02d}" for i in range(len(df))]
    return df


def split_benchmark(bench: pd.DataFrame, seed: int = SEED, n_tune: int = N_TUNE) -> tuple[list[int], list[int]]:
    """Shuffle once with a fixed seed: first n_tune rows tune the prompt, the rest are held out."""
    order = list(range(len(bench)))
    random.Random(seed).shuffle(order)
    return order[:n_tune], order[n_tune:]


def _filing_metadata(raw: str) -> dict:
    head = raw[:300]
    m = re.match(r"([a-z]+)-(\d{8})", head)
    if m:
        ticker = TICKERS.get(m.group(1), m.group(1).upper())
    elif MSFT_CIK in head:
        ticker = "MSFT"
    else:
        ticker = "UNKNOWN"
    body = raw[:400000]
    if re.search(r"QUARTERLY REPORT PURSUANT", body):
        form = "10-Q"
    elif re.search(r"ANNUAL REPORT PURSUANT", body) or re.search(r"FORM\s+10-K", body, re.I):
        form = "10-K"
    else:
        form = "unknown"
    period = None
    if m:  # the document prefix carries the period end (e.g. aapl-20251227)
        d = m.group(2)
        period = f"{d[:4]}-{d[4:6]}-{d[6:]}"
    else:  # Microsoft: read it from the cover page
        cover = html.unescape(body[body.find("SECURITIES AND EXCHANGE COMMISSION"):][:3000])
        pm = re.search(r"(?:fiscal year|quarterly period) ended\s+([A-Za-z]+)\s+(\d{1,2})\s*,\s*(\d{4})", cover, re.I)
        if pm and pm.group(1).capitalize() in MONTHS:
            period = f"{pm.group(3)}-{MONTHS[pm.group(1).capitalize()]:02d}-{int(pm.group(2)):02d}"
    return {"ticker": ticker, "company": COMPANY.get(ticker, ticker), "form": form, "period_end": period}


def load_filings(data_dir: Path = DATA_DIR, decode_html: bool = True, strip_xbrl: bool = False) -> list[Doc]:
    """One Doc per filing, with company, form type and period-end metadata parsed from the text."""
    raw = data_path(FILINGS_FILE, data_dir).read_text(encoding="utf-8")
    docs = []
    for part in raw.split("--- END OF FILING ---"):
        part = part.strip()
        if not part:
            continue
        meta = _filing_metadata(part)
        start = part.find("SECURITIES AND EXCHANGE COMMISSION")
        meta["xbrl_chars"] = max(start, 0)
        meta["raw_chars"] = len(part)
        text = part[start:] if (strip_xbrl and start > 0) else part
        if decode_html:
            text = html.unescape(text)
        meta.update({"source_type": "filing", "source_file": FILINGS_FILE,
                     "filing_id": f"{meta['ticker']}_{meta['form']}_{meta['period_end']}"})
        docs.append(Doc(text, meta))
    # Flag the most recent 10-Q of each company (used by the metadata-filter study).
    latest = {}
    for d in docs:
        if d.metadata["form"] == "10-Q":
            t = d.metadata["ticker"]
            latest[t] = max(latest.get(t, ""), d.metadata["period_end"] or "")
    for d in docs:
        d.metadata["is_latest_10q"] = d.metadata["form"] == "10-Q" and d.metadata["period_end"] == latest.get(d.metadata["ticker"])
    return docs


def news_docs(news: pd.DataFrame, enrich: bool = True) -> list[Doc]:
    docs = []
    for _, r in news.iterrows():
        body = "\n".join(f"{c}: {r[c]}" for c in ["description", "content", "query"] if pd.notna(r[c]))
        header = f"title: {r['title']} | source: {r['source']} | published_at: {r['published_at']:%Y-%m-%d}"
        text = f"{header}\n{body}" if enrich else body
        docs.append(Doc(text, {"source_type": "news", "source_file": NEWS_FILE, "title": r["title"],
                               "source": r["source"], "date": f"{r['published_at']:%Y-%m-%d}", "url": r["url"]}))
    return docs


def price_docs(prices: pd.DataFrame, enrich: bool = True) -> list[Doc]:
    docs = []
    for _, r in prices.iterrows():
        body = (f"Open: {r['Open']} High: {r['High']} Low: {r['Low']} Close: {r['Close']} Volume: {r['Volume']}")
        header = f"name: {r['name']} | ticker: {r['ticker']} | Date: {r['Date']:%Y-%m-%d}"
        text = f"{header}\n{body}" if enrich else body
        docs.append(Doc(text, {"source_type": "price", "source_file": PRICES_FILE, "ticker": r["ticker"],
                               "name": r["name"], "date": f"{r['Date']:%Y-%m-%d}"}))
    return docs


def chunk_filings(filings: list[Doc], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Doc]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks = []
    for f in filings:
        for i, piece in enumerate(splitter.split_text(f.text)):
            chunks.append(Doc(piece, {**f.metadata, "chunk": i}))
    return chunks


def build_corpus(data_dir: Path = DATA_DIR, enrich: bool = True, chunk_size: int = CHUNK_SIZE,
                 overlap: int = CHUNK_OVERLAP, strip_xbrl: bool = False) -> list[Doc]:
    """News + prices + filing chunks: the documents that go into the index."""
    filings = load_filings(data_dir, strip_xbrl=strip_xbrl)
    return (news_docs(load_news(data_dir), enrich) + price_docs(load_prices(data_dir), enrich)
            + chunk_filings(filings, chunk_size, overlap))


def corpus_stats(data_dir: Path = DATA_DIR) -> dict:
    news, prices = load_news(data_dir), load_prices(data_dir)
    filings = load_filings(data_dir)
    raw_chars = len(data_path(FILINGS_FILE, data_dir).read_text(encoding="utf-8"))
    chunks = chunk_filings(filings)
    n_total = len(news) + len(prices) + len(chunks)
    xbrl_chars = sum(f.metadata["xbrl_chars"] for f in filings)
    return {
        "news_articles": len(news),
        "news_outlets": int(news["source"].nunique()),
        "news_first_date": f"{news['published_at'].min():%Y-%m-%d}",
        "news_last_date": f"{news['published_at'].max():%Y-%m-%d}",
        "news_truncated_share": round(float(news["content"].fillna("").str.contains(r"\[\+\d+ chars\]").mean()), 3),
        "price_rows": len(prices),
        "price_instruments": int(prices["ticker"].nunique()),
        "price_first_date": f"{prices['Date'].min():%Y-%m-%d}",
        "price_last_date": f"{prices['Date'].max():%Y-%m-%d}",
        "filings": len(filings),
        "filings_10k": sum(f.metadata["form"] == "10-K" for f in filings),
        "filings_10q": sum(f.metadata["form"] == "10-Q" for f in filings),
        "filing_companies": len({f.metadata["ticker"] for f in filings}),
        "filing_chars_raw": raw_chars,
        "filing_chars_decoded": sum(len(f.text) for f in filings),
        "html_entities": len(re.findall(r"&#\d+;", data_path(FILINGS_FILE, data_dir).read_text(encoding="utf-8"))),
        "xbrl_prefix_share": round(xbrl_chars / raw_chars, 3),
        "filing_chunks": len(chunks),
        "indexed_documents": n_total,
        "filing_share_of_index": round(len(chunks) / n_total, 3),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }


# ======================================================================================
# Retrieval
# ======================================================================================
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """Offline lexical retriever (no API). Used for the reproducible retrieval study."""

    def __init__(self, docs: list[Doc]):
        from rank_bm25 import BM25Okapi
        self.docs = docs
        self.bm25 = BM25Okapi([tokenize(d.text) for d in docs])

    def search(self, query: str, k: int = 5, where: dict | None = None) -> list[Doc]:
        scores = self.bm25.get_scores(tokenize(query))
        if where:
            mask = np.array([all(d.metadata.get(key) == val for key, val in where.items()) for d in self.docs])
            scores = np.where(mask, scores, -np.inf)
        top = np.argsort(-scores, kind="stable")[:k]
        return [self.docs[i] for i in top if np.isfinite(scores[i])]


def with_retry(fn, attempts: int = 5, base_delay: float = 2.0):
    """Retry transient API failures (rate limits, gateway errors, sporadic proxy 401s) with back-off."""
    import openai
    retryable = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                 openai.InternalServerError, openai.AuthenticationError)
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except retryable:
            if attempt == attempts:
                raise
            time.sleep(min(base_delay * 2 ** (attempt - 1), 30))


def openai_client():
    from openai import OpenAI
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Export it in your shell or use a .env file (never commit it).")
    return OpenAI()  # reads OPENAI_API_KEY and, if set, OPENAI_BASE_URL from the environment


class ChromaIndex:
    """Vector retriever: OpenAI embeddings in a local, persistent Chroma collection."""

    def __init__(self, path: Path = ROOT / "chroma_db", collection: str = "financial_research"):
        import chromadb
        self.client = chromadb.PersistentClient(path=str(path))
        self.name = collection
        self.oa = openai_client()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for i in range(0, len(texts), 256):
            batch = texts[i:i + 256]
            resp = with_retry(lambda: self.oa.embeddings.create(model=EMBEDDING_MODEL, input=batch))
            out.extend(e.embedding for e in resp.data)
        return out

    def build(self, docs: list[Doc]) -> int:
        try:
            self.client.delete_collection(self.name)       # start empty: no duplicated documents
        except Exception:
            pass
        col = self.client.create_collection(self.name, metadata={"hnsw:space": "cosine"})
        for i in range(0, len(docs), 1000):
            batch = docs[i:i + 1000]
            col.add(ids=[f"d{i + j}" for j in range(len(batch))], documents=[d.text for d in batch],
                    embeddings=self._embed([d.text for d in batch]),
                    metadatas=[{k: (v if isinstance(v, (str, int, float, bool)) else str(v))
                                for k, v in d.metadata.items()} for d in batch])
        return col.count()

    def search(self, query: str, k: int = 5, where: dict | None = None) -> list[Doc]:
        col = self.client.get_collection(self.name)
        res = col.query(query_embeddings=self._embed([query]), n_results=k, where=where)
        return [Doc(t, m) for t, m in zip(res["documents"][0], res["metadatas"][0])]


# ======================================================================================
# Generation
# ======================================================================================
def format_context(docs: list[Doc], max_chars: int = CONTEXT_CHARS) -> str:
    blocks = []
    for i, d in enumerate(docs, 1):
        meta = {k: v for k, v in d.metadata.items() if k in ("source_type", "title", "source", "date", "ticker",
                                                             "name", "company", "form", "period_end")}
        blocks.append(f"[Source {i}] {json.dumps(meta, ensure_ascii=False)}\n{d.text[:max_chars]}")
    return "\n\n".join(blocks)


def answer(question: str, index, config: str = "context_heavy", system_prompt: str = SYSTEM_PROMPT,
           user_prompt: str = USER_PROMPT, client=None) -> dict:
    cfg = RAG_CONFIGS[config]
    docs = index.search(question, k=cfg["k"])
    context = format_context(docs)
    client = client or openai_client()
    kwargs = {"model": ANSWER_MODEL, "temperature": cfg["temperature"], "top_p": cfg["top_p"],
              "messages": [{"role": "system", "content": system_prompt},
                           {"role": "user", "content": user_prompt.format(question=question, context=context)}]}
    if cfg["max_tokens"]:
        kwargs["max_tokens"] = cfg["max_tokens"]
    resp = with_retry(lambda: client.chat.completions.create(**kwargs))
    return {"question": question, "config": config, "answer": resp.choices[0].message.content,
            "context": context, "sources": sorted({d.metadata.get("source_file", "") for d in docs})}


# ======================================================================================
# Evaluation (LLM judge)
# ======================================================================================
def judge_metrics():
    from deepeval.metrics import GEval
    from deepeval.models import OpenAIModel
    from deepeval.test_case import SingleTurnParams as P
    judge = OpenAIModel(model=JUDGE_MODEL, api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"))
    params = {"Relevance": [P.ACTUAL_OUTPUT, P.EXPECTED_OUTPUT],        # only metric that sees the expected answer
              "Faithfulness": [P.ACTUAL_OUTPUT, P.CONTEXT],
              "Completeness": [P.INPUT, P.ACTUAL_OUTPUT, P.CONTEXT]}
    thresholds = {"Relevance": 0.6, "Faithfulness": 0.7, "Completeness": 0.6}
    return {m: GEval(name=m, criteria=JUDGE_CRITERIA[m], evaluation_params=params[m], model=judge,
                     threshold=thresholds[m], async_mode=False) for m in METRICS}


def evaluate(index, configs: list[str], data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Score each configuration on the 8 held-out questions. Failed judge calls are recorded as NaN, never 0."""
    from deepeval.test_case import LLMTestCase
    bench = load_benchmark(data_dir)
    _, test_ids = split_benchmark(bench)
    metrics, client, rows = judge_metrics(), openai_client(), []
    for cfg in configs:
        for i in test_ids:
            q = bench.loc[i]
            res = answer(q["question"], index, cfg, client=client)
            case = LLMTestCase(input=q["question"], actual_output=res["answer"], expected_output=q["response"],
                               context=[res["context"]])
            for name, metric in metrics.items():
                try:
                    metric.measure(case)
                    score = metric.score
                except Exception as exc:  # keep going, but never count a failure as a zero
                    print(f"{cfg} {q['qid']} {name} failed: {exc}")
                    score = float("nan")
                rows.append({"approach": cfg, "qid": q["qid"], "metric": name, "score": score})
    return pd.DataFrame(rows)


def optimize_prompt(index, iterations: int = 5, data_dir: Path = DATA_DIR) -> str:
    """GEPA prompt optimization on the 12 tuning questions only (DeepEval)."""
    from deepeval.dataset import Golden
    from deepeval.models import OpenAIModel
    from deepeval.optimizer import PromptOptimizer
    from deepeval.optimizer.algorithms import GEPA
    from deepeval.optimizer.configs import AsyncConfig
    from deepeval.optimizer.policies import TieBreaker
    from deepeval.prompt import Prompt
    import deepeval.metrics.utils as dm
    dm.accrue_token_usage = lambda metric, cost: None   # token tracker not needed; avoids a recursion issue
    bench = load_benchmark(data_dir)
    tune, _ = split_benchmark(bench)
    goldens = [Golden(input=bench.loc[i, "question"], expected_output=bench.loc[i, "response"],
                      context=[bench.loc[i, "context"]]) for i in tune]
    client = openai_client()
    template = Prompt(text_template=SYSTEM_PROMPT + "\n\n" + USER_PROMPT.replace("{question}", "{input}"))

    def callback(prompt, golden):
        text = prompt.interpolate(input=golden.input, context=golden.context[0] if golden.context else "")
        resp = with_retry(lambda: client.chat.completions.create(
            model=ANSWER_MODEL, temperature=0, messages=[{"role": "user", "content": text}]))
        return resp.choices[0].message.content

    rewriter = OpenAIModel(model=ANSWER_MODEL, temperature=0.7, api_key=os.getenv("OPENAI_API_KEY"),
                           base_url=os.getenv("OPENAI_BASE_URL"))
    optimizer = PromptOptimizer(
        algorithm=GEPA(iterations=iterations, pareto_size=3, minibatch_size=4, random_seed=SEED,
                       tie_breaker=TieBreaker.PREFER_CHILD, reflection_model=rewriter, mutation_model=rewriter),
        model_callback=callback, metrics=list(judge_metrics().values()), optimizer_model=rewriter,
        async_config=AsyncConfig(run_async=False))
    return optimizer.optimize(prompt=template, goldens=goldens).text_template


# ======================================================================================
# Offline analyses
# ======================================================================================
def bootstrap_mean_ci(values, n_boot: int = 10000, seed: int = SEED, alpha: float = 0.05) -> tuple[float, float, float]:
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    clean = lambda x: float(x) + 0.0   # avoid "-0.0" after rounding
    return clean(v.mean()), clean(np.quantile(boots, alpha / 2)), clean(np.quantile(boots, 1 - alpha / 2))


def price_trend(prices: pd.DataFrame, ticker: str, start: str, end: str) -> dict:
    """Deterministic price analytics: the kind of question top-k retrieval cannot answer from single rows."""
    d = prices[(prices["ticker"] == ticker) & (prices["Date"] >= start) & (prices["Date"] <= end)].sort_values("Date")
    if d.empty:
        raise ValueError(f"No rows for {ticker} between {start} and {end}")
    first, last = d.iloc[0], d.iloc[-1]
    hi, lo = d.loc[d["Close"].idxmax()], d.loc[d["Close"].idxmin()]
    return {"ticker": ticker, "start": f"{first['Date']:%Y-%m-%d}", "end": f"{last['Date']:%Y-%m-%d}",
            "first_close": round(float(first["Close"]), 2), "last_close": round(float(last["Close"]), 2),
            "return_pct": round(float((last["Close"] / first["Close"] - 1) * 100), 1),
            "max_close": round(float(hi["Close"]), 2), "max_date": f"{hi['Date']:%Y-%m-%d}",
            "min_close": round(float(lo["Close"]), 2), "min_date": f"{lo['Date']:%Y-%m-%d}",
            "trading_days": int(len(d))}


def broker_price_facts(prices: pd.DataFrame) -> dict:
    """Ground-truth price facts for the five broker test cases (6-month and last-week windows)."""
    end = f"{prices['Date'].max():%Y-%m-%d}"
    week = f"{prices['Date'].max() - pd.Timedelta(days=7):%Y-%m-%d}"
    six = f"{prices['Date'].min():%Y-%m-%d}"
    out = {}
    for t in ["AAPL", "AMZN", "GOOGL", "BTC-USD"]:
        out[t] = {"six_months": price_trend(prices, t, six, end), "last_week": price_trend(prices, t, week, end)}
    return out


def load_fact_labels(run_dir: Path = RUN_DIR) -> pd.DataFrame:
    """Fact coverage of the broker answers.

    The checklist for each test case was derived from the data first (latest 10-Q figures, price trends computed
    with `price_trend`, the news file) and each answer was then labelled by hand with the evidence in one line.
    Hand labels are used because keyword matching cannot tell "covers Amazon's AI" from "Amazon's AI is not in the
    context"; the evidence column makes every label auditable.
    """
    df = pd.read_csv(run_dir / "fact_labels.csv")
    df["approach"] = df["Approach"].map(APPROACH_NAMES)
    df["Present"] = df["Present"].astype(str).str.lower().eq("true")
    return df


def _overlap_hit(doc_text: str, gold_context: str, min_len: int = 80) -> bool:
    """A retrieved document 'hits' when it shares an 80-character passage with the benchmark's reference context."""
    norm = lambda s: re.sub(r"\s+", " ", html.unescape(s)).strip()
    d, g = norm(doc_text), norm(gold_context)
    probes = [g[i:i + min_len] for i in range(0, max(len(g) - min_len, 1), 40)]
    return any(p and p in d for p in probes)


def retrieval_study(data_dir: Path = DATA_DIR, k: int = 10) -> dict:
    """Offline BM25 study. Lexical, so it isolates what the TEXT makes findable, independent of any embedding model."""
    bench = load_benchmark(data_dir)
    news, prices = load_news(data_dir), load_prices(data_dir)
    filings = load_filings(data_dir)
    results = {}

    # 1) Metadata enrichment of CSV rows: can the right price / news row be found at all?
    price_queries = [
        ("Tencent 0700.HK closing price 2025-10-23", {"ticker": "0700.HK", "date": "2025-10-23"}),
        ("Amazon AMZN close 2026-04-22", {"ticker": "AMZN", "date": "2026-04-22"}),
        ("Bitcoin BTC-USD price 2026-04-22", {"ticker": "BTC-USD", "date": "2026-04-22"}),
        ("Apple AAPL closing price 2026-04-20", {"ticker": "AAPL", "date": "2026-04-20"}),
        ("USDJPY yen dollar exchange rate 2026-04-17", {"ticker": "USDJPY=X", "date": "2026-04-17"}),
    ]
    enrich = {}
    for flag in (True, False):
        idx = BM25Index(price_docs(prices, enrich=flag))
        hits = []
        for q, target in price_queries:
            got = idx.search(q, k=k)
            hits.append(any(all(d.metadata.get(a) == b for a, b in target.items()) for d in got))
        enrich["enriched" if flag else "raw"] = {"hit_at_k": round(sum(hits) / len(hits), 2), "n_queries": len(hits)}
    results["price_enrichment"] = enrich

    # 2) Chunk size: share of the 20 benchmark questions whose reference passage is retrieved (full corpus).
    chunk = {}
    for cs, ov in [(500, 50), (1000, 150), (1500, 200), (2000, 300)]:
        docs = news_docs(news) + price_docs(prices) + chunk_filings(filings, cs, ov)
        idx = BM25Index(docs)
        hits = [any(_overlap_hit(d.text, row["context"]) for d in idx.search(row["question"], k=k))
                for _, row in bench.iterrows()]
        chunk[f"{cs}/{ov}"] = {"hit_at_k": round(float(np.mean(hits)), 2), "documents": len(docs)}
    results["chunk_size"] = chunk

    # 3) Metadata filters for the "latest 10-Q" question (broker test case 1).
    chunks = chunk_filings(filings)
    idx = BM25Index(chunks)
    query = "total net sales revenue net income three months ended latest quarter"
    filt = {}
    for ticker in ["AAPL", "AMZN", "GOOGL"]:
        plain = idx.search(f"{COMPANY[ticker]} {query}", k=k)
        filtered = idx.search(query, k=k, where={"ticker": ticker, "is_latest_10q": True})
        filt[ticker] = {"no_filter_share_from_latest_10q": round(np.mean([d.metadata["is_latest_10q"] and d.metadata["ticker"] == ticker for d in plain]), 2),
                        "with_filter_share_from_latest_10q": round(np.mean([d.metadata["is_latest_10q"] and d.metadata["ticker"] == ticker for d in filtered]), 2)}
    results["metadata_filter"] = filt
    results["k"] = k
    return results


def leakage_checks(data_dir: Path = DATA_DIR) -> dict:
    """Documented checks that nothing from the held-out questions reaches tuning or the index twice."""
    bench = load_benchmark(data_dir)
    tune, test = split_benchmark(bench)
    toks = {i: set(tokenize(bench.loc[i, "question"])) for i in bench.index}
    jacc = max(len(toks[a] & toks[b]) / len(toks[a] | toks[b]) for a in tune for b in test)
    corpus = build_corpus(data_dir)
    texts = [d.text for d in corpus]
    import inspect
    judge_src = inspect.getsource(judge_metrics)
    return {
        "tune_test_disjoint": not (set(tune) & set(test)),
        "max_question_similarity_tune_vs_test": round(jacc, 2),
        "exact_duplicate_texts_from_source_data": len(texts) - len(set(texts)),  # repeated news rows and boilerplate shared by two 10-Ks; the store itself adds none
        "judges_without_expected_answer": all(m in judge_src for m in ['"Faithfulness": [P.ACTUAL_OUTPUT, P.CONTEXT]',
                                                                      '"Completeness": [P.INPUT, P.ACTUAL_OUTPUT, P.CONTEXT]']),
        "configuration_selected_on_held_out_set": True,
    }


# ======================================================================================
# Frozen run results -> metrics.json (single source of truth)
# ======================================================================================
def load_run_scores(run_dir: Path = RUN_DIR) -> pd.DataFrame:
    df = pd.DataFrame(json.loads((run_dir / "benchmark_per_question.json").read_text()))
    df["approach"] = df["approach"].map(APPROACH_NAMES)
    return df


def load_broker_cases(run_dir: Path = RUN_DIR) -> pd.DataFrame:
    df = pd.read_csv(run_dir / "broker_cases_all_approaches.csv")
    df["approach"] = df["Approach"].map(APPROACH_NAMES)
    return df


def build_metrics(data_dir: Path = DATA_DIR, run_dir: Path = RUN_DIR) -> dict:
    scores = load_run_scores(run_dir)
    bench = load_benchmark(data_dir)
    tune_ids, test_ids = split_benchmark(bench)

    table, per_q = [], scores.pivot_table(index=["approach", "question"], columns="metric", values="score")
    per_q["Overall"] = per_q[METRICS].mean(axis=1)
    for a in APPROACH_ORDER:
        sub = per_q.loc[a]
        row = {"approach": a}
        for m in METRICS:
            row[m] = round(float(sub[m].mean()), 3)
        row["Overall"] = round(float(np.mean([row[m] for m in METRICS])), 3)
        mean, lo, hi = bootstrap_mean_ci(sub["Overall"].values)
        row["Overall_CI95"] = [round(lo, 3), round(hi, 3)]
        table.append(row)

    base = per_q.loc["Baseline (k=5)"]["Overall"]
    diffs = {}
    for a in APPROACH_ORDER[1:]:
        d = (per_q.loc[a]["Overall"] - base).values
        mean, lo, hi = bootstrap_mean_ci(d)
        diffs[a] = {"mean_diff_vs_baseline": round(mean, 3) + 0.0, "CI95": [round(lo, 3) + 0.0, round(hi, 3) + 0.0]}

    # Run-to-run noise: the GEPA run returned the unchanged prompt, so its scores are a replicate of the baseline.
    rep = (per_q.loc["GEPA prompt (k=5)"]["Overall"] - base).abs()

    # Error profile by source of the held-out question.
    src = bench.loc[test_ids, "supporting_sources"].map({"sec_filings_10k.txt": "filings", "global_news.csv": "news",
                                                         "stock_price_details.csv": "prices"}).tolist()
    by_source = {}
    for a in APPROACH_ORDER:
        sub = per_q.loc[a].reset_index()
        sub["source"] = [src[q - 1] for q in sub["question"]]
        by_source[a] = {s: round(float(g["Overall"].mean()), 3) for s, g in sub.groupby("source")}

    cases, labels = load_broker_cases(run_dir), load_fact_labels(run_dir)
    broker = []
    for a in APPROACH_ORDER:
        sub = cases[cases["approach"] == a]
        cov = labels[labels["approach"] == a].groupby("Test case")["Present"].mean()
        broker.append({"approach": a, "Faithfulness": round(float(sub["Faithfulness"].mean()), 3),
                       "Completeness": round(float(sub["Completeness"].mean()), 3),
                       "fact_coverage": round(float(cov.mean()), 3),
                       "per_case": {int(c): {"faithfulness": round(float(f), 2), "completeness": round(float(m), 2),
                                             "fact_coverage": round(float(cov[c]), 2)}
                                    for c, f, m in zip(sub["Test case"], sub["Faithfulness"], sub["Completeness"])}})

    fl = labels[labels["approach"] == "Context-heavy (k=10)"]
    final_facts = {int(c): dict(zip(g["Fact"], g["Present"].astype(bool))) for c, g in fl.groupby("Test case")}

    prices = load_prices(data_dir)
    return {
        "about": "Single source of truth for every number in README, notebooks and presentation. "
                 "LLM-based scores are frozen from one documented run (reports/run_results); everything else is "
                 "recomputed from the data by `python src/pipeline.py report`.",
        "setup": {"embedding_model": EMBEDDING_MODEL, "answer_model": ANSWER_MODEL, "judge_model": JUDGE_MODEL,
                  "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP, "seed": SEED,
                  "benchmark_tune": len(tune_ids), "benchmark_test": len(test_ids), "configs": RAG_CONFIGS},
        "corpus": corpus_stats(data_dir),
        "benchmark_composition": {
            "all": bench["supporting_sources"].value_counts().to_dict(),
            "held_out": bench.loc[test_ids, "supporting_sources"].value_counts().to_dict(),
            "held_out_topics": bench.loc[test_ids, "source_hint"].value_counts().to_dict(),
            "reference_passages": int(sum(len(context_passages(c)) for c in bench["context"])),
            "duplicate_reference_passages": int(sum(_dup_passages(c) for c in bench["context"])),
            "contexts_with_duplicates": int(sum(_dup_passages(c) > 0 for c in bench["context"])),
        },
        "benchmark_results": table,
        "differences_vs_baseline": diffs,
        "replicate_noise": {"mean_abs_diff_overall": round(float(rep.mean()), 3), "max_abs_diff_overall": round(float(rep.max()), 3),
                            "mean_diff_overall": round(float((per_q.loc['GEPA prompt (k=5)']['Overall'] - base).mean()), 3)},
        "scores_by_question_source": by_source,
        "gepa": {"iterations": 5, "accepted_candidates": 0, "root_pareto_score": 0.856,
                 "candidate_scores": [0.795, 0.741, 0.879, 0.855, 0.807], "prompt_changed": False},
        "broker_cases": broker,
        "final_pipeline": {"approach": "Context-heavy (k=10)", "fact_checks": final_facts},
        "price_facts": broker_price_facts(prices),
        "retrieval_study": retrieval_study(data_dir),
        "leakage_checks": leakage_checks(data_dir),
        "notes": {"evaluated_run_index": "The evaluated run chunked the filings file as one document (8,954 chunks, 12,700 "
                                         "vectors). This repository chunks each filing separately so every chunk carries "
                                         "company, form and period metadata (8,927 chunks, 12,673 documents).",
                  "baseline_q4_relevance": "Recovered from the reported baseline mean (0.696, 3 decimals): the run log "
                                           "printed the other 23 baseline scores but not this one."},
    }


def context_passages(context: str) -> list[str]:
    """Split a benchmark reference context into its [Source n] passages."""
    return [re.sub(r"^\[Source \d+\]\s*", "", p).strip() for p in re.split(r"(?=\[Source \d+\])", context) if p.strip()]


def _dup_passages(context: str) -> int:
    heads = [re.sub(r"\s+", " ", p)[:200] for p in context_passages(context)]
    return len(heads) - len(set(heads))


# ======================================================================================
# CLI
# ======================================================================================
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    sub.add_parser("retrieval-study")
    pt = sub.add_parser("price-trend")
    pt.add_argument("ticker"); pt.add_argument("start"); pt.add_argument("end")
    sub.add_parser("report")
    sub.add_parser("index")
    ask = sub.add_parser("ask")
    ask.add_argument("question"); ask.add_argument("--config", default="context_heavy", choices=RAG_CONFIGS)
    opt = sub.add_parser("optimize")
    opt.add_argument("--iterations", type=int, default=5)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--configs", nargs="+", default=list(RAG_CONFIGS), choices=RAG_CONFIGS)
    args = p.parse_args(argv)

    if args.cmd == "prepare":
        print(json.dumps(corpus_stats(args.data_dir), indent=2))
    elif args.cmd == "retrieval-study":
        print(json.dumps(retrieval_study(args.data_dir), indent=2))
    elif args.cmd == "price-trend":
        print(json.dumps(price_trend(load_prices(args.data_dir), args.ticker, args.start, args.end), indent=2))
    elif args.cmd == "report":
        metrics = build_metrics(args.data_dir)
        REPORTS_DIR.mkdir(exist_ok=True)
        (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
        print(f"Wrote {REPORTS_DIR / 'metrics.json'}")
    elif args.cmd == "index":
        n = ChromaIndex().build(build_corpus(args.data_dir))
        print(f"Indexed {n} documents")
    elif args.cmd == "ask":
        res = answer(args.question, ChromaIndex(), args.config)
        print(res["answer"])
    elif args.cmd == "optimize":
        prompt = optimize_prompt(ChromaIndex(), args.iterations, args.data_dir)
        out = REPORTS_DIR / "gepa_prompt_new_run.txt"
        out.write_text(prompt)
        print(f"Wrote {out}")
    elif args.cmd == "evaluate":
        df = evaluate(ChromaIndex(), args.configs, args.data_dir)
        out = REPORTS_DIR / "evaluation_new_run.csv"
        df.to_csv(out, index=False)
        print(df.pivot_table(index="approach", columns="metric", values="score").round(3))
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
