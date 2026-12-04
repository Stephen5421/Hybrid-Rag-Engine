<div align="center">

# 🧠 Multi-Encyclopedia Data-Aware Hybrid RAG

**A zero-framework, end-to-end Retrieval-Augmented Generation engine built from scratch in Python.**  
*Combines structure-aware Parent-Child chunking, INT8 dense embeddings, vectorized SciPy CSC-BM25, weighted RRF, MiniLM/TinyBERT reranking, a SQLite structured sidecar, Conversational Memory, and Corrective RAG (CRAG).*

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-HNSW-orange?style=for-the-badge)](https://www.trychroma.com/)
[![SQLite](https://img.shields.io/badge/SQLite-Data--Aware-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlite.org/)

</div>

---

## ✨ Why This Project?

Most RAG tutorials stop at *"split PDF into 500-token chunks → embed → top-k vector search."* That breaks down immediately on real-world, multi-domain documents:
* **Exact terms & symbols** (`amu`, `Locarno Pact`, `Dobsonian`) get diluted in pure vector search.
* **Flat chunking** mashes unrelated dictionary entries or visual species factboxes together.
* **Top-K retrieval** cannot answer analytical questions like *"What are the 5 heaviest animals?"* or *"Which cats are Endangered?"*
* **Mixed eras** (1926 history vs. 2017 zoology vs. modern astronomy) need explicit provenance and guardrails.

This repo solves each of those **from scratch**—no LangChain/LlamaIndex abstractions—across **3 distinct encyclopedias**:

| Corpus | Domain Tag | Era | Scale | Structure |
| :--- | :--- | :--- | :--- | :--- |
| **1926 *Encyclopædia Britannica* (13th Ed.)** | `history_1926` | `1926` | 23,943 chunks | Historical multi-page prose (1910–1926) |
| **2017 DK *Animal Encyclopedia*** | `zoology` | `2017` | 2,535 flat / 10,194 child | Visual species spreads + structured factboxes |
| **Philip's *Astronomy Encyclopedia*** | `astronomy` | `modern` | 2,431 flat / 9,302 child | Dense A–Z glossary + ALL-CAPS cross-references |

---

## 🏗️ Architecture

```mermaid
flowchart TD
    Q["User Question + Chat History"] --> P["Data-Aware Planner & Query Intelligence"]
    P -->|"Out of Era / Scope"| CR["Catalog Refusal (0 tokens)"]
    P -->|"sql_aggregate / sql_then_rag"| SQL["SQLite Sidecar (facts.db)<br/>1,453 Species · 3,253 Glossary"]
    P -->|"hybrid_rag (Raw / Rewrite / HyDE / Multi-Query)"| H["Parallel Hybrid Search"]

    subgraph H["Parallel Hybrid Search"]
        D["ChromaDB Cosine HNSW<br/>INT8 BGE-Small-en-v1.5"]
        S["SciPy CSC-BM25<br/>Masked Sparse Search"]
    end

    D --> RRF["Domain-Weighted RRF"]
    S --> RRF
    RRF --> RR["FlashRank Cross-Encoder<br/>MiniLM-L-12-v2 / TinyBERT-L-2-v2"]
    RR --> SB["Small-to-Big Parent Expansion<br/>+ 1-Hop Astronomy Cross-Refs"]
    SB --> G{"CRAG Grader (< 0.40)<br/>& Confidence Gate (< 0.15)"}
    G -->|"Low Score"| RE["Corrective Query Retry"]
    RE --> RR
    G -->|"Still < 0.15"| REF["Safe Refusal (0 LLM tokens)"]
    G -->|"Grounded"| LLM["Resilient LLM Router<br/>FreeLLMAPI -> Groq -> Gemini"]
    SQL --> LLM
    LLM --> ANS["Era-Aware Answer + [source_file, Page X] Citations"]
```

---

## 🚀 Five Stages Built Into One Lab

* **Stage 1 — Multi-Domain Incremental RAG:** Manifest-tracked PDF ingestion (`src/ingest.py`) & resumable ChromaDB sync (`src/embed_index.py`) so new encyclopedias index without re-encoding existing corpora.
* **Stage 2 — Structure-Aware Parent-Child (`Small-to-Big`):** PyMuPDF font/layout parsing (`src/stage2_chunker.py`) splits DK spreads at `>= 13pt` species headers and Astronomy at bold `>= 8pt` headwords, indexing contextualized `~450`-char child chunks and expanding winners to full parent sections.
* **Stage 3 — Query Intelligence & 1-Hop Cross-Refs:** Auto-Routing, Query Rewriting, **HyDE**, **Multi-Query Decomposition**, back-of-book index filtering (`p.612+`), switchable FlashRank rerankers, and 1-hop ALL-CAPS cross-reference following (`src/query_intelligence.py`).
* **Stage 4 — Conversational Memory & CRAG:** Resolves follow-up pronouns (`"it"`, `"the males"`) in the planner call and runs a **Corrective RAG** retry loop on weak/borderline retrievals (`< 0.40`).
* **Data-Aware RAG:** Read-only SQLite sidecar (`src/structured_store.py` → `storage/facts.db`) for analytical & filtered queries, domain-weighted RRF, and `[Era: ...]` provenance attribution.

---

## 📊 Stage 5 Benchmark: Baseline vs. Full Pipeline

Benchmarked across a **12-query multi-domain RAG Triad suite** (`src/evaluate.py` → `storage/eval_results.json`) covering all 3 encyclopedias, multi-turn follow-ups, cross-corpus comparison, and scoped/global traps:

| Metric | Baseline Vector RAG | Full Pipeline (Stages 1–4) |
| :--- | :---: | :---: |
| **Retrieval Hit Rate** | `9/9 (100%)` | `9/9 (100%)` |
| **Auto-Routing Accuracy** | — | `6/9 (67%)` |
| **Inline Citation Compliance** | `7/9 (78%)` | `7/9 (78%)` |
| **Trap Refusal (incl. Scoped Trap)** | `3/3 (100%)` | `3/3 (100%)` |
| **RAG Triad: Context Relevance** | `2.78 / 5` | **`4.22 / 5`** |
| **RAG Triad: Faithfulness** | `2.11 / 5` | **`3.22 / 5`** |
| **RAG Triad: Answer Relevance** | `3.22 / 5` | **`4.33 / 5`** |

---

## ⚡ Quickstart

```powershell
# 1. Clone & set up environment
git clone https://github.com/Stephen5421/Hybrid-Rag-Engine.git
cd Hybrid-Rag-Engine
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configure API keys (.env)
copy .env.example .env
# Add FREELLMAPI_API_KEY, GROQ_API_KEY, or GEMINI_API_KEY

# 3. Drop PDFs into data/raw_pdfs/ and build indexes
python src\ingest.py
python src\embed_index.py
python src\stage2_chunker.py
python src\stage2_index.py
python src\structured_store.py

# 4. Launch the interactive Streamlit lab (or run the benchmark)
streamlit run src\app.py
python src\evaluate.py
```

<details>
<summary><strong>📁 Project Structure</strong> (click to expand)</summary>

```graphql
RAG/
├── data/
│   └── raw_pdfs/               # Source PDFs (excluded from git)
├── src/
│   ├── corpus_config.py        # Paths, domain taxonomy, weighted RRF profiles & prompts
│   ├── llm_router.py           # FreeLLMAPI -> Groq -> Gemini failover client
│   ├── ingest.py               # Stage 1: Incremental PDF parsing & manifest tracking
│   ├── embed_index.py          # Stage 1: Incremental ChromaDB HNSW sync
│   ├── stage2_chunker.py       # Stage 2: Font/layout-aware Parent-Child chunker
│   ├── stage2_index.py         # Stage 2: Child-chunk ChromaDB + CSC-BM25 indexer
│   ├── structured_store.py     # Data-Aware: SQLite sidecar (facts.db) & read-only runner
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
└── requirements.txt            # Python dependencies
```

</details>
