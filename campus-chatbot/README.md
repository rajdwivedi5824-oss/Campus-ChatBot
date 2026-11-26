# Campus Service Chatbot with Semantic FAQ Matching

An academic project that answers university campus-service questions over a
single FAQ dataset using **three independently implemented retrieval algorithms**,
compared with a real evaluation harness instead of assertions.

| # | Algorithm | Implementation | No. of files |
|---|-----------|----------------|--------------|
| A | Keyword matching | Hand-written preprocessing + weighted keyword overlap | `algorithms/keyword_matching.py` |
| B | TF-IDF cosine similarity | scikit-learn `TfidfVectorizer` (unigrams + bigrams) | `algorithms/tfidf_retrieval.py` |
| C | Semantic similarity | `sentence-transformers/all-MiniLM-L6-v2` embeddings + cosine | `algorithms/semantic_search.py` |

All three read the **same 100-FAQ dataset** and the **same 60 paraphrased test
queries**, so the comparison measures retrieval methods, not data differences.

> **Demonstration data notice.** Every answer in `data/faqs.json` is sample
> content written for this project. It does **not** describe the real policies of
> any university. Replace it with your institution's official information before
> using the chatbot for anything other than a demonstration.

---

## Measured results

Produced by `python -m evaluation.evaluator` on 60 paraphrased queries, 100 FAQs,
`top_k = 3`, on a Windows machine with a CPU-only PyTorch build. Latency excludes
the one-time warm-up (recorded as `dataset.warm_up = true` in the JSON).

| Algorithm | Top-1 | Top-3 | MRR | P@3 | R@3 | Fallback rate | Mean latency | p95 |
|---|---|---|---|---|---|---|---|---|
| Semantic (MiniLM) | **0.967** | **1.000** | **0.981** | 0.333 | **1.000** | 0.033 | 11.13 ms | 12.81 ms |
| Auto (cascade) | 0.967 | 0.983 | 0.975 | 0.328 | 0.983 | 0.000 | 11.69 ms | 13.46 ms |
| TF-IDF | 0.850 | 0.950 | 0.894 | 0.317 | 0.950 | 0.133 | 0.32 ms | 0.39 ms |
| Keyword | 0.817 | 0.917 | 0.864 | 0.306 | 0.917 | 0.133 | 0.09 ms | 0.12 ms |

Accuracy figures are identical between runs; latency varies by a millisecond or
so with machine load. The authoritative numbers are always the ones in
`data/evaluation_results.json` after running the evaluator.

Findings worth reporting:

* Semantic retrieval places the expected FAQ **first for 58/60** queries and
  **inside the top 3 for all 60**, versus 49/60 and 51/60 for the lexical methods.
* Precision@3 is capped at 0.333 because the gold set has exactly one expected
  FAQ per query; recall@3 is the more informative metric here.
* Auto mode answers every query (0% fallback) but is **slightly worse than
  always-semantic** on Top-3/MRR, because for the two queries where semantic
  falls below 0.45 it substitutes TF-IDF. This trade-off is stated rather than
  hidden.
* The two semantic misses are documented in `data/evaluation_results.json`
  (`algorithms.semantic.misses`) with their expected/predicted IDs and ranks.

---

## Architecture

```
                        data/faqs.json (100 FAQs, 10 categories)
                                     │
                     core/faq_store.py (load + schema validation)
                                     │
        ┌────────────────────────────┼────────────────────────────┐
        ▼                            ▼                            ▼
 algorithms/keyword_matching   algorithms/tfidf_retrieval   algorithms/semantic_search
 (preprocessing + overlap)     (TfidfVectorizer + cosine)   (MiniLM embeddings + cosine)
        │                            │                            │
        └────────────┬───────────────┴────────────────────────────┘
                     ▼
        core/retrieval_result.py  (identical RetrievalResult contract)
                     ▼
             core/chatbot_engine.py
   per-algorithm thresholds · auto cascade · fallback · CSV logging
             │                                 │
             ▼                                 ▼
      app.py + pages/                  data/conversations.csv
  (chat, comparison, evaluation,      data/unanswered_queries.csv
   analytics, FAQ management)                  │
             │                                 ▼
             └── utils/services.py ──► pages/3_Analytics.py
                 (cached engine)

 evaluation/evaluator.py ──► data/evaluation_results.json ──► pages/2_Evaluation.py
```

**Request flow in the chat:** question → engine picks the algorithm (or the auto
cascade) → retriever returns ranked `RetrievalMatch` objects → threshold decides
answer vs fallback → the answer, score and timing are logged to CSV.

### Design decisions

* **One result contract.** All retrievers return `RetrievalResult` with
  `rank, faq_id, question, answer, category, score, matched_terms,
  retrieval_time_ms`, so the engine, UI, evaluator and logs need no special cases.
* **Per-algorithm thresholds.** 0.35 / 0.25 / 0.45 because the three scores live
  on different scales. **Scores are similarities, never calibrated
  probabilities** — a score of 0.62 does not mean 62% likely to be correct.
* **Persisted embeddings, not ChromaDB.** Vectors are cached in
  `vector_db/faq_embeddings.npy` with a JSON sidecar holding the model name,
  count, dimension and a SHA-256 fingerprint of the embedded text. The cache is
  reused only when the fingerprint matches. `chromadb` stays in
  `requirements.txt` as a reserved option for a future vector-store upgrade but
  **is not imported anywhere**; `CHROMA_COLLECTION` / `ANONYMIZED_TELEMETRY` are
  likewise reserved.
* **Logging never breaks a reply.** CSV writes are wrapped; an unreadable or
  outdated log is rotated rather than crashing a chat response.

---

## Project structure

```
campus-chatbot/
├── app.py                        # Chat page (entry point)
├── pages/
│   ├── 1_Algorithm_Comparison.py # One question, three algorithms side by side
│   ├── 2_Evaluation.py           # Dashboard over data/evaluation_results.json
│   ├── 3_Analytics.py            # Real usage from the conversation logs
│   └── 4_FAQ_Management.py       # Browse / add / edit / delete / import / export
├── algorithms/                   # One module per retrieval method
│   ├── keyword_matching.py
│   ├── tfidf_retrieval.py
│   └── semantic_search.py
├── core/
│   ├── preprocessing.py          # Shared normalisation, stopwords, light stemmer
│   ├── retrieval_result.py       # RetrievalMatch / RetrievalResult
│   ├── chatbot_engine.py         # Cascade, thresholds, fallback, CSV logging
│   ├── faq_store.py              # Dataset load/save + validation
│   └── faq_admin.py              # CSV import/export, backups, id assignment
├── evaluation/
│   ├── metrics.py                # Precision@k, recall@k, Top-k, MRR, fallback
│   └── evaluator.py              # Runs all algorithms, writes the JSON report
├── utils/
│   ├── config.py                 # Settings (paths, thresholds, theme colours)
│   ├── logger.py                 # Console + rotating logs/app.log
│   ├── helpers.py                # JSON/CSV helpers, formatting
│   ├── services.py               # Cached engine/data for all pages
│   └── ui.py                     # Shared CSS and presentational blocks
├── data/
│   ├── faqs.json                 # 100 FAQs across 10 categories
│   ├── test_queries.json         # 60 paraphrased queries with expected FAQ ids
│   ├── conversations.csv         # Generated: answered questions
│   ├── unanswered_queries.csv    # Generated: fallback questions
│   └── evaluation_results.json   # Generated: evaluation report
├── vector_db/                    # Generated: embedding cache + model weights
├── tests/                        # 158 pytest tests
├── .streamlit/config.toml        # Theme + server settings
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup

Requires **Python 3.11+** (tested on 3.13) and ~2 GB of disk for CPU PyTorch.

### Windows PowerShell

```powershell
cd campus-chatbot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env      # optional: adjust thresholds or model
```

### macOS / Linux

```bash
cd campus-chatbot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

No API keys, paid services or cloud accounts are required; everything runs
locally. The first semantic question downloads all-MiniLM-L6-v2 (~90 MB) into
`vector_db/models/`.

## Run

```powershell
streamlit run app.py
```

Open <http://localhost:8501>. The sidebar links to all five pages. The first
question after a restart waits a few seconds while the model and index load;
later answers are ~10–15 ms for semantic retrieval.

## Useful commands

```powershell
# Validate the FAQ and test-query datasets
python -m core.faq_store

# Regenerate the evaluation report (writes data/evaluation_results.json)
python -m evaluation.evaluator

# Evaluate only some algorithms, or change top-k
# (a subset run overwrites evaluation_results.json; finish with a full run)
python -m evaluation.evaluator --algorithms semantic keyword --top-k 5

# Run the test suite
python -m pytest -q

# Byte-compile every module
python -m compileall -q .
```

---

## Pages

| Page | What it does |
|---|---|
| **Chat** (`app.py`) | Chat interface with session history, algorithm selector (Auto/Keyword/TF-IDF/Semantic), top-k, threshold display, source/score expander, distinct fallback card, cached engine and the demonstration-data notice. Answered questions go to `conversations.csv`, fallbacks to `unanswered_queries.csv`. |
| **Algorithm Comparison** | Runs one question through all three retrievers, showing each best score against its own threshold, "would answer / would fall back", matched words, ranked table, timings and an agreement summary. |
| **Evaluation** | Reads the saved report: metric cards, accuracy and latency charts, per-category Top-1 table, misses with expected/predicted IDs and ranks. Explains precision@3's ceiling. |
| **Analytics** | Reads the real logs: answered/unanswered counts, fallback share, median/mean/p95 response time, algorithm mix, category distribution, latency histogram, most frequent unanswered questions, recent conversations, CSV downloads. |
| **FAQ Management** | Browse/search/filter and preview; add with generated id; edit; confirm-gated delete; CSV export and import (append with fresh ids or replace); every write validates, backs up `faqs.json` and clears cached indexes. |

---

## Datasets

### `data/faqs.json`

A JSON array; every record has exactly these fields:

```json
{
  "id": "FAQ011",
  "category": "Library Timings",
  "question": "What are the library closing hours?",
  "answer": "The sample central library closes at 10 PM on all working days. The reading hall remains open until 11 PM during the end-semester examination period.",
  "keywords": ["library", "closing", "hours", "timing", "night"],
  "paraphrases": ["When does the library shut?", "Till what time is the library open at night?"]
}
```

100 records, 10 per category: Hostel Complaints, Library Timings, Fee Payments,
Student ID Cards, Transportation, Examination, Attendance, Scholarships, Academic
Information, Administrative Services. `core/faq_store.py` rejects missing fields,
duplicate ids, duplicate questions, empty answers/keywords and unknown categories.

### `data/test_queries.json`

60 paraphrased queries, six per category, each with `id`, `query`,
`expected_faq_id` and `category`. The wording deliberately avoids the FAQ text
(e.g. *"The money left my bank account but the fee portal still shows unpaid"*)
so that lexical and semantic retrieval can be separated. All expected ids are
validated against the FAQ dataset.

---

## Retrieval and confidence

**Keyword** (`score = 0.70 × query_coverage + 0.30 × faq_coverage`): curated
keyword hits weigh 1.0, question/paraphrase hits 0.6. Scores are capped at 1.0.

**TF-IDF**: each FAQ is indexed as `question + keywords (twice) + paraphrases`
(the answer text is deliberately excluded); score is cosine similarity between
the query vector and the FAQ vector.

**Semantic**: each FAQ is embedded as `question + paraphrases`; score is cosine
similarity between the query embedding and the FAQ embedding, computed with
normalised vectors.

**Auto mode** tries semantic → TF-IDF → keyword and stops at the first result
that clears that algorithm's threshold. When none does, the engine returns the
fixed fallback text (`utils/config.py: FALLBACK_ANSWER`) and logs the question as
unanswered; it never presents a sub-threshold FAQ as the answer.

## Evaluation metrics (`evaluation/metrics.py`)

* `precision@k` — hits in the top k divided by **k** (standard IR denominator).
* `recall@k` — hits in the top k divided by the number of relevant FAQs.
* `Top-1` / `Top-k` accuracy — share of queries whose first / any top-k result is correct.
* `MRR` — mean of `1/rank` of the first correct result.
* `fallback_rate` — share of queries where the system declined to answer.
* `latency` — mean, median, p95 and max retrieval milliseconds.

---

## Configuration

Settings live in `utils/config.py` and can be overridden by environment variables
or a local `.env` (see `.env.example`). Paths are derived from `utils/config.py`
so there are no hardcoded absolute paths.

| Variable | Default | Meaning |
|----------|---------|---------|
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `KEYWORD_THRESHOLD` | `0.35` | Keyword score needed to answer |
| `TFIDF_THRESHOLD` | `0.25` | TF-IDF cosine needed to answer |
| `SEMANTIC_THRESHOLD` | `0.45` | Embedding cosine needed to answer |
| `TOP_K` | `3` | Results ranked per query |
| `DEFAULT_ALGORITHM` | `semantic` | Chat page default (`semantic`, `tfidf`, `keyword`, `auto`) |
| `APP_TITLE` | `Campus Service Chatbot` | Page title |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `CHROMA_COLLECTION` | `campus_faqs` | Reserved (ChromaDB not used) |
| `ANONYMIZED_TELEMETRY` | `false` | Reserved (ChromaDB not used) |

---

## Tests

`python -m pytest -q` currently reports **158 passed**:

| File | Focus |
|---|---|
| `test_preprocessing.py` | normalisation, tokenisation, stopwords, stemming |
| `test_keyword_matching.py` | index, ranking, thresholds, determinism |
| `test_tfidf_retrieval.py` | vectoriser config, ranking, known answers, explainability |
| `test_semantic_retrieval.py` | lazy loading, cache reuse, graceful degradation, model tests that **skip** when torch/model is unavailable |
| `test_chatbot_engine.py` | per-algorithm answers, cascade, fallback, CSV schema, missing model |
| `test_metrics.py` | hand-checked metric values, edge cases |
| `test_evaluator.py` | report structure, persistence, exact 3-FAQ corpus, forced fallbacks |
| `test_faq_admin.py` | CSV round trip, import errors, id assignment, backups, save safety |

Tests that need the embedding model skip cleanly on a machine without
`sentence-transformers`, so the suite stays green without the heavy dependency.

---

## Troubleshooting

* **First semantic answer is slow (seconds).** Expected: model load + first
  inference. Later answers are ~10 ms. Keep the app running rather than
  restarting it repeatedly.
* **`You are sending unauthenticated requests to the HF Hub`.** Harmless; only
  affects download rate limits. Set `HF_TOKEN` to silence it.
* **Hugging Face symlink warning on Windows.** Harmless; set
  `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to silence it. Enabling Developer Mode
  removes it entirely.
* **Nav shows "app" for the chat page.** Streamlit labels the entry script by
  filename; renaming would require moving to `st.navigation`.
* **Thresholds feel wrong.** Tune them in `.env`, restart Streamlit, and re-run
  `python -m evaluation.evaluator` to see the effect on measured metrics.

## Limitations

* English-only, single-turn retrieval: no conversation context, no generation,
  no multi-hop reasoning.
* The FAQ dataset is demonstration content (see the notice at the top).
* 60 test queries with one gold answer each is a small evaluation set; P@3 is
  structurally capped and per-category figures rest on only six queries.
* Auto mode can be marginally worse than always-semantic on ranking quality.
* CSV logs and FAQ writes assume a single local user (no multi-process locking).
* ChromaDB is listed as a dependency but not used; persistence is the NumPy cache
  described above.
