# Hybrid RAG Engine: Sub-70ms Retrieval with INT8 Embeddings, CSC-BM25 & Reranking

> **A zero-framework, end-to-end Retrieval-Augmented Generation (RAG) system** engineered in Python—combining INT8-quantized dense embeddings, a vectorized SciPy CSC-BM25 sparse index, Reciprocal Rank Fusion (RRF), TinyBERT cross-encoder reranking, and a zero-token Confidence Gate. Benchmarked across 3,000+ pages of the *1926 Encyclopaedia Britannica (13th Edition Supplementary Volumes)*.

An end-to-end, production-style **Retrieval-Augmented Generation (RAG)** system built from scratch in Python without heavy orchestration wrappers. Indexed on the **Three New Supplementary Volumes of the 1926 *Encyclopaedia Britannica* (13th Edition)**—covering global history, science, aviation, archaeology, and politics from **1910 to 1926**—this project benchmarks a naive vector baseline against a sub-70 ms CPU hybrid retrieval and reranking pipeline.

## Architecture Overview

```scss
[Raw 1926 PDFs] ──► PyMuPDF Page Extraction + OCR De-Hyphenation + Recursive Overlap Splitting
                          │
            ┌─────────────┴─────────────┐
            ▼                           ▼
   [ChromaDB (Cosine HNSW)]    [SciPy CSC Sparse Matrix]
   INT8 BGE-Small-en-v1.5       Vectorized Okapi BM25
            │                           │
            └──────► Parallel Search ◄──┘
                            │
                            ▼
             [Reciprocal Rank Fusion (RRF)]  ──► Top 8 Merged Candidates
                            │
                            ▼
          [FlashRank Cross-Encoder Reranker] ──► ms-marco-TinyBERT-L-2-v2 (Top 4)
                            │
                            ▼
             [Fast-Fail Confidence Gate]     ──► Score < 0.15? Immediate Refusal (0 LLM tokens)
                            │
                            ▼
         [Resilient Multi-Provider Generator]──► FreeLLMAPI Router ──► Groq ──► Gemini
                            │
                            ▼
             [Grounded Answer + Citations]   ──►
```

## Key Engineering Highlights

*   **Historical OCR Ingestion (`src/ingest.py`):** Extracts text page-by-page using `PyMuPDF` while preserving `source_file` and `page_number` metadata. Includes regex de-hyphenation (`(\w+)-\n(\w+)`), `<80`\-character filtering to skip engraving plates/blank leaves, and recursive semantic boundary splitting (`1,500` chars with `200`\-char sliding overlap).
    
*   **Sub-70 ms CPU Hybrid Retrieval (`src/fast_hybrid_rag.py`):**
    
    *   **INT8 Dynamic Quantization:** Compresses `BAAI/bge-small-en-v1.5` linear layers on CPU with an in-memory query embedding cache.
    *   **Vectorized SciPy CSC-BM25:** Precomputes Okapi BM25 term weights into a Compressed Sparse Column matrix for `~1–2 ms` exact keyword lookups (catching proper nouns like *Mustafa Kemal*, *Locarno Pact*, and *Tell el 'Obeid*).
    *   **Parallel Execution & RRF:** Runs dense vector search and sparse BM25 concurrently via `ThreadPoolExecutor` and merges rankings via Reciprocal Rank Fusion ($k=60$).
    *   **Cross-Encoder Reranking & Confidence Gate:** Uses quantized `ms-marco-TinyBERT-L-2-v2` to filter out noisy illustration captions and skips the LLM call completely when top relevance falls below `0.15`.
*   **Multi-Provider LLM Resilience:** Routes generation through a local **FreeLLMAPI** gateway (`http://127.0.0.1:31415/v1`) with instant `max_retries=0` failover to **Groq** (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `llama-3.1-8b-instant`) and **Google Gemini** (`gemini-3.8-flash`).
    
*   **Automated Evaluation & Citation UI (`src/evaluate.py`, `src/app.py`):** Benchmarks Baseline vs. Fast Hybrid RAG across a 10-question golden test set (7 historical queries + 3 post-1926/out-of-scope traps) and exposes an interactive Streamlit chat interface with expandable source excerpts and latency telemetry.
    

## Project Structure

```graphql
RAG/
├── data/
│   └── raw_pdfs/               # Place the 3 Archive.org 1926 Britannica PDFs here
├── src/
│   ├── ingest.py               # Step 1: Page-level PDF parsing, OCR cleanup & recursive chunking
│   ├── embed_index.py          # Step 2: BGE-Small embedding generation & ChromaDB HNSW indexing
│   ├── baseline_rag.py         # Step 3: Single-stage vector RAG baseline with strict citations
│   ├── fast_hybrid_rag.py      # Step 4: Parallel INT8 Dense + CSC-BM25 + RRF + TinyBERT Reranker
│   ├── evaluate.py             # Step 5a: 10-query Golden Benchmark (Hit Rate, Guardrails, Latency)
│   └── app.py                  # Step 5b: Interactive Streamlit research assistant UI
├── storage/                    # Local ChromaDB, CSC-BM25 cache, FlashRank cache & eval JSON
├── .env.example                # Environment variable template
├── .gitignore                  # Excludes secrets, .venv, raw PDFs, and binary indexes
├── requirements.txt            # Python dependencies
└── README.md
```

## Quickstart & Setup

### 1\. Clone & Create Virtual Environment

```powershell
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2\. Add the Dataset

Download the **1926 *Encyclopaedia Britannica* (13th Edition — Three New Supplementary Volumes)** PDFs (`ENCYCLOPEDIA 1.pdf`, `ENCYCLOPEDIA 2.pdf`, `ENCYCLOPEDIA 3.pdf`) from the Internet Archive and place them inside `data/raw_pdfs/`.

### 3\. Configure API Keys

Copy `.env.example` to `.env` and add your keys:

```powershell
copy .env.example .env
```

### 4\. Build Indexes & Launch

```powershell
# Step 1: Parse PDFs and create overlapping chunks
python src\ingest.py

# Step 2: Generate embeddings and populate ChromaDB
python src\embed_index.py

# Step 3 / 4: Run CLI Q&A (Baseline or Fast Hybrid)
python src\baseline_rag.py
python src\fast_hybrid_rag.py

# Step 5: Run automated benchmark & launch Streamlit UI
python src\evaluate.py
streamlit run src\app.py
```

## Key Engineering Lessons & Fixes

*   **Closed-World Historical Grounding:** Because the 1926 supplementary volumes cover 1910–1926 updates rather than general zoology or post-1926 history, out-of-scope prompts (e.g., *“Tell me about a Lion”*, *“Penicillin discovery in 1928”*) test guardrail adherence against incidental keyword collisions (such as the *“Napier Lion”* aero-engine).
*   **Module-Independent Cache Serialization:** Vectorized BM25 vocabulary and SciPy CSC sparse matrices are serialized as raw Python primitives (`dict`, `csc_matrix`, `list`) rather than custom class instances so `pickle` loads cleanly regardless of entrypoint (`fast_hybrid_rag.py`, `evaluate.py`, or `app.py`).
*   **Zero-Sleep Provider Failover:** Setting `max_retries=0` on the OpenAI-compatible client prevents 7–16 second SDK backoff stalls on `429` rate limits, immediately failing over across backup models/providers.
