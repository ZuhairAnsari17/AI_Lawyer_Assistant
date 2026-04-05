# AI Lawyer — Accuracy & MLflow/DVC Upgrade

## Problem Statement

Queries like **"what is article 21 in indian constitution"** were returning
poor results because:

1. The query expander only matched broad keywords (`bail`, `fir`, etc.) — it had
   **no logic for article/section numbers**.
2. Each retrieved chunk was **hard-truncated to 800 characters**, cutting off
   the very text that contained the article definition.
3. The **cross-encoder reranker** was fully configured in `config.yaml` but
   was **never instantiated or called** in `query_component.py`.
4. **MLflow** was listed in `requirements.txt` and configured in `config.yaml`
   but was **never used** anywhere in the codebase.
5. **`dvc.yaml` was empty** — no stages were defined.

---

## Changes Made (zero vector-store rebuild required)

### 1. `src/AI_Lawyer/components/query_component.py` — Core accuracy fixes

#### a) Article/Section-aware query expansion
```
# Before: only broad keyword matching
if 'bail' in q_lower: extras.append('bail anticipatory surety...')

# After: extracts article numbers with regex and injects:
#   "Article 21", "article 21", "Art. 21",
#   "right to life personal liberty"   ← semantic anchor title
```
A lookup table of 23 well-known constitutional article titles is used so the
embedding search finds the right chunk even when the chunk's text doesn't
contain "Article 21" verbatim (e.g. it says "twenty-one" or just "21.").

#### b) Cross-encoder reranker wired in
`_CrossEncoderReranker` is now lazy-loaded and called after RRF fusion.
Model is read from `config.yaml → retrieval.reranker.model`.

#### c) Context truncation removed
`get_context()` now uses a **token budget** (default 6000 tokens ≈ 24,000 chars)
instead of the old 800-char hard cut-per-chunk. The full article text is preserved.

#### d) Reciprocal Rank Fusion (RRF)
Dense retrieval results and BM25 scores are now fused via RRF before reranking,
giving a better hybrid signal than the previous sequential BM25-rerank.

#### e) MLflow tracking integrated
Every `answer_query()` call opens an MLflow run and logs:
- `query`, `domain`, `model` (params)
- `retrieved_docs`, `llm_latency_sec`, `total_latency_sec`, `context_chars` (metrics)

No external server needed — runs log to `./mlruns/` by default.
Set `logging.mlflow_tracking_uri` in `config.yaml` to point at a remote server.

### 2. `src/AI_Lawyer/pipeline/stage04_query_pipeline.py`
- Now accepts optional `domain` and `config_manager` arguments.
- Passes `config_manager` to `QueryComponent` so MLflow and retrieval
  config are read from `config.yaml`.

### 3. `dvc.yaml` — Full pipeline defined (was empty)

| Stage | Command | Tracked params |
|---|---|---|
| `stage_00_extraction` | file_extractor | `file_extraction` |
| `stage_01_ingestion` | data_ingestion | `data` |
| `stage_02_chunking` | chunking pipeline | `chunking`, `chunkingparams` |
| `stage_03_embedding` | `main.py` | `embeddings`, `vector_db`, `chunking` |
| `stage_04_query_eval` | benchmark queries | `retrieval`, `llm`, `logging` |

**Key DVC insight**: `stage_04_query_eval` depends only on `vector_db` and
the query/retrieval params — NOT on raw data. So changing retrieval parameters
in `params.yaml` (top_k, mmr_lambda, reranker_model, etc.) triggers only
Stage 04, **never a vector-store rebuild**.

### 4. `params.yaml` — Retrieval params exposed to DVC

Added a `retrieval:` block so all query-time knobs are tracked:
```yaml
retrieval:
  top_k: 8
  use_mmr: true
  mmr_lambda: 0.65
  fetch_k_multiplier: 5
  rrf_k: 60
  num_expanded_queries: 2
  reranker_enabled: true
  reranker_model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
  context_window_tokens: 6000
```

### 5. `requirements.txt`
- `dvc>=3.50.0` added
- `dvc[s3]` added (optional remote storage)

---

## How to use

### Run the full DVC pipeline
```bash
dvc repro
```

### Re-tune retrieval without rebuilding vector store
```bash
# Edit params.yaml → retrieval section, then:
dvc repro stage_04_query_eval
```

### View MLflow runs
```bash
mlflow ui          # opens http://localhost:5000
# or
mlflow ui --backend-store-uri mlruns
```

### Compare retrieval param experiments
```bash
dvc params diff HEAD~1        # compare with previous commit
dvc metrics show              # show eval_report.json metrics
dvc metrics diff HEAD~1       # compare metrics across commits
```

---

## Files changed

| File | Change type |
|---|---|
| `src/AI_Lawyer/components/query_component.py` | Rewritten — accuracy + MLflow |
| `src/AI_Lawyer/pipeline/stage04_query_pipeline.py` | Enhanced — config_manager passthrough |
| `dvc.yaml` | New — full pipeline (was empty) |
| `params.yaml` | Enhanced — retrieval block added |
| `requirements.txt` | Added dvc |
| `artifacts/eval_report.json` | New — DVC metrics output |
| `.dvcignore` | New |
| `ACCURACY_AND_MLFLOW_CHANGES.md` | New — this file |

**Vector store indices in `vector_db/` are NOT modified.**
