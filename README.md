# Multi-Encyclopedia Data-Aware Hybrid RAG Engine

> **A zero-framework, end-to-end Retrieval-Augmented Generation (RAG) system** engineered in Python—combining structure-aware Parent-Child (Small-to-Big) chunking, INT8-quantized dense embeddings, vectorized SciPy CSC-BM25, weighted Reciprocal Rank Fusion (RRF), MiniLM/TinyBERT cross-encoder reranking, Data-Aware SQLite + Catalog routing, Conversational Memory, and a Corrective RAG (CRAG) self-correction loop.

Built from scratch in Python without heavy orchestration frameworks, this system indexes three distinct reference corpora (**28,909 flat chunks** and **19,496 contextual Stage 2 child chunks**):
* **1926 *Encyclopædia Britannica* (13th Edition Supplementary Volumes, 1910–1926)** (`history_1926`)
* **2017 DK *Animal Encyclopedia*** (`zoology` — visual species factboxes & habitats)
* **Philip's *Astronomy Encyclopedia*** (`astronomy` — dense A–Z glossary entries & ALL-CAPS cross-references)

---

## Architecture Overview

```scss
[User Query + Chat History]
       │
       ▼
[Data-Aware Planner & Query Intelligence (src/query_intelligence.py)]
  ├─ Conversational Condensation (resolves follow-up pronouns)
  ├─ Catalog Refusal (blocks out-of-era / out-of-scope traps at 0 retrieval tokens)
  ├─ Strategy Selection: sql_aggregate | sql_then_rag | hybrid_rag
  └─ Query Transform: Raw | Rewrite | HyDE | Multi-Query Decomposition
       │
       ├─────────────────────────────┬──────────────────────────────┐
       ▼                             ▼                              ▼
[SQLite Sidecar (facts.db)]   [ChromaDB (Cosine HNSW)]     [SciPy CSC Sparse Matrix]
1,453 Species Factboxes       INT8 BGE-Small-en-v1.5       Vectorized Okapi BM25
3,253 Astronomy Glossary      (Filtered by domain/era)     (Boolean domain mask)
       │                             │                              │
       │                             └────► Weighted RRF ◄──────────┘
       │                                          │
       │                                          ▼
       │                         [FlashRank Cross-Encoder Reranker]
       │                         (MiniLM-L-12-v2 or TinyBERT-L-2-v2)
       │                                          │
       │                                          ▼
       │                         [Small-to-Big Parent Expansion + 1-Hop Cross-Refs]
       │                                          │
       │                                          ▼
       │                         [CRAG Grader & Retry (<0.40) + Confidence Gate (<0.15)]
       │                                          │
       └──────────────────────────────────────────┴──► [Resilient Multi-Provider LLM]
                                                       FreeLLMAPI -> Groq -> Gemini
                                                                  │
                                                                  ▼
                                                       [Era-Aware Answer + Citations]
```

---

## Key Engineering Highlights

* **Stage 1 — Multi-Domain Incremental Ingestion (`src/ingest.py`, `src/embed_index.py`):**
  Tracks PDF metadata via `data/ingest_manifest.json` so newly added encyclopedias are parsed and embedded incrementally without re-encoding existing corpora, tagging every chunk with `domain`, `domain_label`, and `era`.
* **Stage 2 — Structure-Aware Parent-Child & Contextual Chunking (`src/stage2_chunker.py`, `src/stage2_index.py`):**
  Uses PyMuPDF layout/font metadata (`page.get_text("dict")`) to split DK Animal spreads at `>= 13pt` species headers and Astronomy pages at bold `>= 8pt` A–Z headwords. Indexes `~450`-char child chunks prefixed with `[Domain | Section | Page]` and expands top child hits back to full Parent sections (`Small-to-Big`).
* **Stage 3 — Query Intelligence & 1-Hop Cross-References (`src/query_intelligence.py`, `src/fast_hybrid_rag.py`):**
  Supports **Auto-Routing**, **Query Rewriting**, **HyDE** (Hypothetical Document Embedding for dense search), **Multi-Query Decomposition** for cross-corpus comparisons, back-of-book index filtering (`p.612+`), switchable FlashRank rerankers (`ms-marco-MiniLM-L-12-v2` / `ms-marco-TinyBERT-L-2-v2`), and **1-hop ALL-CAPS cross-reference expansion** in Astronomy.
* **Stage 4 — Conversational Memory & Corrective RAG (`CRAG`):**
  Condenses follow-up turns into standalone queries in one unified planner call, grades weak/borderline retrievals (`< 0.40`), triggers a corrective rewrite/retry pass, and enforces a zero-token **Confidence Gate** (`< 0.15`) on unanswerable queries.
* **Data-Aware RAG (`src/structured_store.py`):**
  Extracts **1,453** structured species factboxes (`status`, `weight_kg_max`, `length_cm_max`, `social_unit`, `location`) and **3,253** astronomy glossary entries into a read-only SQLite sidecar (`storage/facts.db`), enabling `sql_aggregate` and `sql_then_rag` analytical queries alongside domain-weighted RRF and `[Era: ...]` attribution.
* **Resilient Multi-Provider Generation (`src/llm_router.py`):**
  Routes through a local **FreeLLMAPI** gateway (`http://127.0.0.1:31415/v1`) with `max_retries=0` failover to **Groq** and **Google Gemini**.

---

## Stage 5 Evaluation: Baseline vs. Full Pipeline (`src/evaluate.py`)

Evaluated across a **12-query multi-domain RAG Triad benchmark** (1926 Britannica, Animal Encyclopedia, Astronomy Encyclopedia, multi-turn follow-up, cross-corpus relativity comparison, domain-scoped trap, and global out-of-scope traps — see `storage/eval_results.json`):

| Metric | Baseline Vector RAG (Flat 1500-char) | Full Pipeline (Stages 1–4) |
| :--- | :--- | :--- |
| **Retrieval Hit Rate** | `9/9 (100%)` | `9/9 (100%)` |
| **Auto-Routing Accuracy** | N/A | `6/9 (67%)` |
| **Inline Citation Compliance** | `7/9 (78%)` | `7/9 (78%)` |
| **Trap Refusal (incl. Scoped Trap)** | `3/3 (100%)` | `3/3 (100%)` |
| **RAG Triad: Context Relevance** | `2.78 / 5` | **`4.22 / 5`** |
| **RAG Triad: Faithfulness** | `2.11 / 5` | **`3.22 / 5`** |
| **RAG Triad: Answer Relevance** | `3.22 / 5` | **`4.33 / 5`** |

---

## Project Structure

```graphql
RAG/
├── data/
│   └── raw_pdfs/               # Place your source PDFs here
├── src/
│   ├── corpus_config.py        # Shared paths, domain taxonomy, weighted RRF profiles & prompts
│   ├── llm_router.py           # FreeLLMAPI -> Groq -> Gemini failover client
│   ├── ingest.py               # Stage 1: Incremental PDF parsing, OCR cleanup & manifest tracking
│   ├── embed_index.py          # Stage 1: Incremental ChromaDB HNSW vector sync
│   ├── stage2_chunker.py       # Stage 2: Font/layout-aware Parent-Child contextual chunker
│   ├── stage2_index.py         # Stage 2: Child-chunk ChromaDB + CSC-BM25 indexer
│   ├── structured_store.py     # Data-Aware: SQLite sidecar builder (facts.db) & read-only runner
│   ├── query_intelligence.py   # Stage 3/4 + Data-Aware: Router, Rewrite, HyDE, Multi-Query & CRAG
│   ├── baseline_rag.py         # Single-stage dense vector baseline (CLI)
│   ├── hybrid_rag.py           # Early dense + BM25 prototype (CLI)
│   ├── fast_hybrid_rag.py      # Production engine: INT8 BGE, CSC-BM25, Reranker, CRAG & SQL
│   ├── evaluate.py             # Stage 5: 12-query Multi-Domain RAG Triad benchmark
│   └── app.py                  # Interactive Streamlit lab UI across all stages
├── storage/
│   └── eval_results.json       # Saved Stage 5 benchmark report
├── .env.example                # Environment variable template
├── .gitignore                  # Excludes secrets, .venv, raw PDFs, binary indexes & SQLite DBs
├── requirements.txt            # Python dependencies
└── README.md
```

---

## Quickstart & Setup

### 1. Clone & Create Virtual Environment

```powershell
git clone https://github.com/Stephen5421/hybrid-rag-engine.git
cd hybrid-rag-engine
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Add Datasets & Configure Keys

Place your PDFs inside `data/raw_pdfs/` (the current configuration supports the three 1926 *Encyclopædia Britannica* supplementary volumes, *animal-encyclopedia.pdf*, and *AstronomyEncyclopedia.pdf*).

Copy `.env.example` to `.env` and add at least one provider key (`FREELLMAPI_API_KEY`, `GROQ_API_KEY`, or `GEMINI_API_KEY`):

```powershell
copy .env.example .env
```

### 3. Build Indexes & Launch

```powershell
# Stage 1: Incremental flat PDF chunking & ChromaDB embeddings
python src\ingest.py
python src\embed_index.py

# Stage 2: Structure-aware Parent-Child chunking & child indexing
python src\stage2_chunker.py
python src\stage2_index.py

# Data-Aware SQLite sidecar (species_facts, astronomy_glossary, corpus_catalog)
python src\structured_store.py

# Run 12-query RAG Triad evaluation or launch the Streamlit UI
python src\evaluate.py
streamlit run src\app.py
```
