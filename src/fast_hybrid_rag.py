from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import pickle
import re
import time
import chromadb
from dotenv import load_dotenv
from flashrank import Ranker, RerankRequest
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
import numpy as np
from openai import APIError as OpenAIAPIError
from openai import OpenAI
from scipy import sparse
from sentence_transformers import SentenceTransformer
import torch

# Anchored to your Windows project directory
PROJECT_ROOT = Path(r"C:\Users\steph\Desktop\Interview Practice Projects\RAG")
ENV_PATH = PROJECT_ROOT / ".env"
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed_chunks.json"
CHROMA_DIR = PROJECT_ROOT / "storage" / "chroma_db"
SPARSE_BM25_CACHE = PROJECT_ROOT / "storage" / "sparse_bm25_csc.pkl"
RERANK_CACHE_DIR = PROJECT_ROOT / "storage" / "flashrank_cache"

load_dotenv(dotenv_path=ENV_PATH)

COLLECTION_NAME = "britannica_1926"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
FAST_RERANK_MODEL = "ms-marco-TinyBERT-L-2-v2"

# Direct fallbacks if the local FreeLLMAPI app is closed
GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]
GEMINI_FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

SYSTEM_PROMPT = """You are a strict historical research assistant answering questions using ONLY the provided excerpts from the 1926 Encyclopaedia Britannica.

Rules you must never break:
1. Rely EXCLUSIVELY on the provided context excerpts. Do NOT use outside or modern post-1926 knowledge.
2. Cite the exact source file and page number inline after every factual claim using the format:.
3. If the provided excerpts do not contain enough information to answer the question, state clearly: "The provided excerpts do not contain information to answer this question." Do not guess or extrapolate.
4. Preserve the historical perspective and terminology of the 1926 text."""

TOKEN_PATTERN = re.compile(r"\b\w+\b")


def tokenize(text: str) -> list[str]:
  return TOKEN_PATTERN.findall(text.lower())


class SparseBM25Index:
  """Vectorized SciPy CSC sparse-matrix BM25 retriever (~1-2 ms per query)."""

  def __init__(
      self,
      vocab: dict[str, int],
      weight_matrix: sparse.csc_matrix,
      chunk_ids: list[str],
  ) -> None:
    self.vocab = vocab
    self.weight_matrix = weight_matrix
    self.chunk_ids = chunk_ids

  @classmethod
  def build(
      cls, chunks: list[dict], k1: float = 1.5, b: float = 0.75
  ) -> "SparseBM25Index":
    """Precompute exact Okapi BM25 term-document weights as a CSC sparse matrix."""
    num_docs = len(chunks)
    chunk_ids = [c["chunk_id"] for c in chunks]

    tokenized_docs = [tokenize(c["text"]) for c in chunks]
    doc_lengths = np.array(
        [len(doc) for doc in tokenized_docs], dtype=np.float32
    )
    avgdl = float(doc_lengths.mean()) if num_docs > 0 else 1.0

    vocab: dict[str, int] = {}
    doc_freq: dict[int, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    tfs: list[int] = []

    for doc_idx, tokens in enumerate(tokenized_docs):
      if not tokens:
        continue
      counts: dict[int, int] = {}
      for tok in tokens:
        term_id = vocab.get(tok)
        if term_id is None:
          term_id = len(vocab)
          vocab[tok] = term_id
        counts[term_id] = counts.get(term_id, 0) + 1

      for term_id, tf in counts.items():
        rows.append(doc_idx)
        cols.append(term_id)
        tfs.append(tf)
        doc_freq[term_id] = doc_freq.get(term_id, 0) + 1

    rows_arr = np.array(rows, dtype=np.int32)
    cols_arr = np.array(cols, dtype=np.int32)
    tf_arr = np.array(tfs, dtype=np.float32)

    idf_arr = np.zeros(len(vocab), dtype=np.float32)
    for term_id, df in doc_freq.items():
      idf_arr[term_id] = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)

    norms = k1 * (1.0 - b + b * (doc_lengths[rows_arr] / avgdl))
    weights = idf_arr[cols_arr] * ((tf_arr * (k1 + 1.0)) / (tf_arr + norms))

    weight_matrix = sparse.csc_matrix(
        (weights, (rows_arr, cols_arr)),
        shape=(num_docs, len(vocab)),
        dtype=np.float32,
    )
    return cls(vocab=vocab, weight_matrix=weight_matrix, chunk_ids=chunk_ids)

  def search(self, query: str, top_k: int = 15) -> list[str]:
    term_ids = [
        self.vocab[tok] for tok in set(tokenize(query)) if tok in self.vocab
    ]
    if not term_ids:
      return []

    scores = np.asarray(self.weight_matrix[:, term_ids].sum(axis=1)).ravel()
    positive_count = int(np.count_nonzero(scores > 0))
    if positive_count == 0:
      return []

    k = min(top_k, positive_count)
    top_indices = np.argpartition(scores, -k)[-k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
    return [self.chunk_ids[i] for i in top_indices]


class FastHybridRAG:
  """Low-latency CPU Hybrid RAG routed through FreeLLMAPI (with direct fallbacks)."""

  def __init__(self) -> None:
    self.freellm_url = os.getenv(
        "FREELLMAPI_BASE_URL", "http://127.0.0.1:31415/v1"
    ).strip()
    self.freellm_key = os.getenv("FREELLMAPI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    has_freellm = bool(
        self.freellm_key and "paste-your-unified-key" not in self.freellm_key
    )
    has_groq = bool(groq_key and "your_actual_groq" not in groq_key)
    has_gemini = bool(gemini_key and "your_existing_gemini" not in gemini_key)

    if not (has_freellm or has_groq or has_gemini):
      raise EnvironmentError(
          f"No valid API keys found in {ENV_PATH}. Add FREELLMAPI_API_KEY,"
          " GROQ_API_KEY, or GEMINI_API_KEY."
      )

    if not CHROMA_DIR.exists() or not CHUNKS_PATH.exists():
      raise FileNotFoundError(
          "Missing ChromaDB index or processed_chunks.json. Run Steps 1 and 2"
          " first."
      )

    t0 = time.perf_counter()
    print("1/4 Loading & INT8-quantizing BGE embedding model on CPU...")
    self.embed_model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
    try:
      self.embed_model[0].auto_model = torch.ao.quantization.quantize_dynamic(
          self.embed_model[0].auto_model,
          {torch.nn.Linear},
          dtype=torch.qint8,
      )
    except Exception as quant_err:
      print(f"  [!] INT8 quantization skipped ({quant_err}); using FP32.")

    self._query_vec_cache: dict[str, list[list[float]]] = {}
    self.chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    self.collection = self.chroma_client.get_collection(name=COLLECTION_NAME)

    print("2/4 Loading chunks & vectorized CSC-BM25 index...")
    self.chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    self.chunk_lookup = {item["chunk_id"]: item for item in self.chunks}
    self.bm25 = self._load_or_build_sparse_bm25()

    print("3/4 Loading quantized TinyBERT Cross-Encoder reranker...")
    RERANK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    self.reranker = Ranker(
        model_name=FAST_RERANK_MODEL, cache_dir=str(RERANK_CACHE_DIR)
    )

    print("4/4 Connecting FreeLLMAPI + fallback clients & warming up pipeline...")
    self.freellm_client = (
        OpenAI(
            api_key=self.freellm_key, base_url=self.freellm_url, max_retries=0
        )
        if has_freellm
        else None
    )
    self.groq_client = (
        OpenAI(
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1",
            max_retries=0,
        )
        if has_groq
        else None
    )
    self.gemini_client = (
        genai.Client(api_key=gemini_key) if has_gemini else None
    )
    self._executor = ThreadPoolExecutor(max_workers=2)

    _ = self.retrieve_and_rerank("warmup query", candidate_k=5, final_k=2)
    print(f"System initialized & warmed up in {time.perf_counter() - t0:.2f}s.")

  def _load_or_build_sparse_bm25(self) -> SparseBM25Index:
    """Cache raw primitives so pickle works from any entrypoint (evaluate.py / app.py)."""
    if SPARSE_BM25_CACHE.exists():
      try:
        with SPARSE_BM25_CACHE.open("rb") as f:
          cached = pickle.load(f)
        if (
            isinstance(cached, dict)
            and cached.get("num_chunks") == len(self.chunks)
            and "vocab" in cached
            and "weight_matrix" in cached
            and "chunk_ids" in cached
        ):
          return SparseBM25Index(
              vocab=cached["vocab"],
              weight_matrix=cached["weight_matrix"],
              chunk_ids=cached["chunk_ids"],
          )
      except (AttributeError, KeyError, EOFError, pickle.UnpicklingError):
        print("  [!] Rebuilding BM25 cache in module-independent format...")

    print("  Building vectorized CSC-BM25 matrix (one-time build)...")
    index = SparseBM25Index.build(self.chunks)
    SPARSE_BM25_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with SPARSE_BM25_CACHE.open("wb") as f:
      pickle.dump(
          {
              "num_chunks": len(self.chunks),
              "vocab": index.vocab,
              "weight_matrix": index.weight_matrix,
              "chunk_ids": index.chunk_ids,
          },
          f,
      )
    return index

  def _dense_search(self, query: str, top_k: int = 15) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    query_vec = self._query_vec_cache.get(query)
    if query_vec is None:
      query_vec = self.embed_model.encode(
          [query], normalize_embeddings=True
      ).tolist()
      if len(self._query_vec_cache) > 256:
        self._query_vec_cache.clear()
      self._query_vec_cache[query] = query_vec

    results = self.collection.query(query_embeddings=query_vec, n_results=top_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return results["ids"][0], elapsed_ms

  def _sparse_search(self, query: str, top_k: int = 15) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    ids = self.bm25.search(query, top_k=top_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ids, elapsed_ms

  def _reciprocal_rank_fusion(
      self,
      dense_ids: list[str],
      bm25_ids: list[str],
      rrf_k: int = 60,
      top_n: int = 8,
  ) -> list[dict]:
    rrf_scores: dict[str, float] = {}
    hit_sources: dict[str, list[str]] = {}

    for rank, cid in enumerate(dense_ids, start=1):
      rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
      hit_sources.setdefault(cid, []).append(f"Vec#{rank}")

    for rank, cid in enumerate(bm25_ids, start=1):
      rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
      hit_sources.setdefault(cid, []).append(f"BM25#{rank}")

    sorted_ids = sorted(
        rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True
    )[:top_n]

    fused: list[dict] = []
    for cid in sorted_ids:
      chunk = self.chunk_lookup.get(cid)
      if chunk:
        fused.append({
            "chunk_id": cid,
            "text": chunk["text"],
            "source_file": chunk["metadata"]["source_file"],
            "page_number": chunk["metadata"]["page_number"],
            "origin": "+".join(hit_sources[cid]),
        })
    return fused

  def retrieve_and_rerank(
      self, query: str, candidate_k: int = 15, final_k: int = 4
  ) -> tuple[list[dict], dict[str, float]]:
    """Run parallel Hybrid Search -> RRF (top 8) -> TinyBERT Rerank with timing stats."""
    t_total = time.perf_counter()

    future_dense = self._executor.submit(self._dense_search, query, candidate_k)
    future_sparse = self._executor.submit(
        self._sparse_search, query, candidate_k
    )

    dense_ids, dense_ms = future_dense.result()
    bm25_ids, bm25_ms = future_sparse.result()

    t_fuse = time.perf_counter()
    fused_candidates = self._reciprocal_rank_fusion(
        dense_ids, bm25_ids, rrf_k=60, top_n=8
    )
    fuse_ms = (time.perf_counter() - t_fuse) * 1000.0

    if not fused_candidates:
      return [], {
          "dense_ms": dense_ms,
          "bm25_ms": bm25_ms,
          "fuse_ms": fuse_ms,
          "rerank_ms": 0.0,
          "total_ms": (time.perf_counter() - t_total) * 1000.0,
      }

    t_rerank = time.perf_counter()
    passages = [
        {
            "id": item["chunk_id"],
            "text": item["text"],
            "meta": {
                "source_file": item["source_file"],
                "page_number": item["page_number"],
                "origin": item["origin"],
            },
        }
        for item in fused_candidates
    ]
    reranked = self.reranker.rerank(
        RerankRequest(query=query, passages=passages)
    )
    rerank_ms = (time.perf_counter() - t_rerank) * 1000.0

    final_chunks: list[dict] = []
    for res in reranked[:final_k]:
      final_chunks.append({
          "chunk_id": res["id"],
          "text": res["text"],
          "source_file": res["meta"]["source_file"],
          "page_number": res["meta"]["page_number"],
          "origin": res["meta"]["origin"],
          "rerank_score": round(float(res["score"]), 4),
      })

    timings = {
        "dense_ms": round(dense_ms, 1),
        "bm25_ms": round(bm25_ms, 1),
        "fuse_ms": round(fuse_ms, 2),
        "rerank_ms": round(rerank_ms, 1),
        "total_ms": round((time.perf_counter() - t_total) * 1000.0, 1),
    }
    return final_chunks, timings

  def build_context_block(self, chunks: list[dict]) -> str:
    sections = []
    for idx, chunk in enumerate(chunks, start=1):
      header = (
          f"--- Excerpt {idx} | Source: {chunk['source_file']}, "
          f"Page {chunk['page_number']} ---"
      )
      sections.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(sections)

  def _generate_with_fallback(self, user_prompt: str) -> tuple[str, str]:
    """Route through FreeLLMAPI first, then fall back to direct Groq/Gemini."""
    last_error = None

    # 1. Primary: Local FreeLLMAPI Router (auto-rotates across all enabled providers)
    if self.freellm_client is not None:
      for route_profile in ["auto", "auto:smart"]:
        try:
          completion = self.freellm_client.chat.completions.create(
              model=route_profile,
              temperature=0.1,
              messages=[
                  {"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user_prompt},
              ],
          )
          routed_model = getattr(completion, "model", route_profile)
          return (
              completion.choices[0].message.content,
              f"FreeLLMAPI -> {routed_model}",
          )
        except Exception as err:
          print(
              f"  [!] FreeLLMAPI ({route_profile}) unavailable ({err})."
              " Switching..."
          )
          last_error = err

    # 2. Direct Groq Fallback
    if self.groq_client is not None:
      for model_name in GROQ_MODELS:
        try:
          completion = self.groq_client.chat.completions.create(
              model=model_name,
              temperature=0.1,
              messages=[
                  {"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user_prompt},
              ],
          )
          return (
              completion.choices[0].message.content,
              f"Groq ({model_name})",
          )
        except OpenAIAPIError as err:
          last_error = err

    # 3. Direct Gemini Fallback
    if self.gemini_client is not None:
      for model_name in GEMINI_FALLBACK_MODELS:
        try:
          response = self.gemini_client.models.generate_content(
              model=model_name,
              contents=user_prompt,
              config=types.GenerateContentConfig(
                  system_instruction=SYSTEM_PROMPT,
                  temperature=0.1,
              ),
          )
          return response.text, f"Gemini ({model_name})"
        except genai_errors.APIError as err:
          if err.code in {429, 500, 502, 503, 504}:
            last_error = err
            continue
          raise

    raise RuntimeError(f"All LLM providers failed. Last error: {last_error}")

  def ask(
      self, query: str, final_k: int = 4, min_rerank_score: float = 0.15
  ) -> str:
    chunks, timings = self.retrieve_and_rerank(
        query, candidate_k=15, final_k=final_k
    )

    print("\n" + "=" * 82)
    print(
        f"RETRIEVAL LATENCY: {timings['total_ms']} ms total "
        f"(Vector: {timings['dense_ms']} ms | Sparse BM25: {timings['bm25_ms']} ms | "
        f"Rerank: {timings['rerank_ms']} ms)"
    )
    for i, c in enumerate(chunks, start=1):
      snippet = c["text"][:115].replace("\n", " ")
      print(
          f"  [{i}] Rerank: {c['rerank_score']:.4f} | {c['origin']:<16} "
          f"| {c['source_file']} (p. {c['page_number']}) -> {snippet}..."
      )
    print("=" * 82)

    if not chunks or chunks[0]["rerank_score"] < min_rerank_score:
      print("[Fast-Fail Confidence Gate: Low relevance — skipped LLM API call]")
      return (
          "The provided excerpts do not contain information to answer this"
          " question."
      )

    context_block = self.build_context_block(chunks)
    user_prompt = (
        f"Context Excerpts:\n{context_block}\n\n"
        f"Question: {query}\n\n"
        "Answer using only the context excerpts above and include inline"
        " citations:"
    )

    answer_text, used_model = self._generate_with_fallback(user_prompt)
    print(f"[Generated by: {used_model}]")
    return answer_text


if __name__ == "__main__":
  rag = FastHybridRAG()
  print(
      "\nFast Hybrid RAG (FreeLLMAPI Router) ready! Type 'exit' to quit.\n"
  )

  while True:
    user_query = input("Ask Britannica (1926): ").strip()
    if not user_query:
      continue
    if user_query.lower() in {"exit", "quit"}:
      break

    answer = rag.ask(user_query, final_k=4)
    print(f"\nANSWER:\n{answer}\n")