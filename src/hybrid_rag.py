import json
import os
from pathlib import Path
import pickle
import re
import chromadb
from dotenv import load_dotenv
from flashrank import Ranker, RerankRequest
from google import genai
from google.genai import errors
from google.genai import types
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# Anchored to your Windows project directory
PROJECT_ROOT = Path(r"C:\Users\steph\Desktop\Interview Practice Projects\RAG")
ENV_PATH = PROJECT_ROOT / ".env"
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed_chunks.json"
CHROMA_DIR = PROJECT_ROOT / "storage" / "chroma_db"
BM25_CACHE_PATH = PROJECT_ROOT / "storage" / "bm25_index.pkl"
RERANK_CACHE_DIR = PROJECT_ROOT / "storage" / "flashrank_cache"

load_dotenv(dotenv_path=ENV_PATH)

COLLECTION_NAME = "britannica_1926"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANK_MODEL_NAME = "ms-marco-MiniLM-L-12-v2"

FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

SYSTEM_PROMPT = """You are a strict historical research assistant answering questions using ONLY the provided excerpts from the 1926 Encyclopaedia Britannica.

Rules you must never break:
1. Rely EXCLUSIVELY on the provided context excerpts. Do NOT use outside or modern post-1926 knowledge.
2. Cite the exact source file and page number inline after every factual claim using the format:.
3. If the provided excerpts do not contain enough information to answer the question, state clearly: "The provided excerpts do not contain information to answer this question." Do not guess or extrapolate.
4. Preserve the historical perspective and terminology of the 1926 text."""


def tokenize(text: str) -> list[str]:
  """Lowercase word tokenizer that strips punctuation for clean BM25 matching."""
  return re.findall(r"\b\w+\b", text.lower())


class HybridRAG:
  """Hybrid Dense + BM25 Retriever with RRF Fusion and Cross-Encoder Reranking."""

  def __init__(self) -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_actual_api_key_here":
      raise EnvironmentError(
          f"Valid GEMINI_API_KEY not found. Check your .env file at:\n{ENV_PATH}"
      )

    if not CHROMA_DIR.exists() or not CHUNKS_PATH.exists():
      raise FileNotFoundError(
          "Missing ChromaDB index or processed_chunks.json. Run Steps 1 and 2"
          " first."
      )

    print("1/4 Loading dense embedding model & ChromaDB...")
    self.embed_model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
    self.chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    self.collection = self.chroma_client.get_collection(name=COLLECTION_NAME)

    print("2/4 Loading chunks & building/loading BM25 keyword index...")
    self.chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    self.chunk_lookup = {item["chunk_id"]: item for item in self.chunks}
    self.bm25 = self._load_or_build_bm25()

    print("3/4 Loading FlashRank Cross-Encoder reranker...")
    RERANK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    self.reranker = Ranker(
        model_name=RERANK_MODEL_NAME, cache_dir=str(RERANK_CACHE_DIR)
    )

    print("4/4 Connecting Gemini client...")
    self.llm_client = genai.Client(api_key=api_key)

  def _load_or_build_bm25(self) -> BM25Okapi:
    """Load cached BM25 index from disk, or build and cache it if missing."""
    if BM25_CACHE_PATH.exists():
      with BM25_CACHE_PATH.open("rb") as f:
        cached = pickle.load(f)
      if cached.get("num_chunks") == len(self.chunks):
        return cached["bm25"]

    tokenized_corpus = [tokenize(item["text"]) for item in self.chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    BM25_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with BM25_CACHE_PATH.open("wb") as f:
      pickle.dump({"num_chunks": len(self.chunks), "bm25": bm25}, f)
    return bm25

  def _dense_search(self, query: str, top_k: int = 20) -> list[str]:
    """Return top_k chunk_ids ranked by cosine similarity in ChromaDB."""
    query_vec = self.embed_model.encode(
        [query], normalize_embeddings=True
    ).tolist()
    results = self.collection.query(query_embeddings=query_vec, n_results=top_k)
    return results["ids"][0]

  def _bm25_search(self, query: str, top_k: int = 20) -> list[str]:
    """Return top_k chunk_ids ranked by BM25 exact keyword relevance."""
    query_tokens = tokenize(query)
    if not query_tokens:
      return []

    scores = self.bm25.get_scores(query_tokens)
    # Pair indices with positive scores and sort descending
    scored_indices = [
        (idx, score) for idx, score in enumerate(scores) if score > 0
    ]
    scored_indices.sort(key=lambda pair: pair[1], reverse=True)

    return [self.chunks[idx]["chunk_id"] for idx, _ in scored_indices[:top_k]]

  def _reciprocal_rank_fusion(
      self,
      dense_ids: list[str],
      bm25_ids: list[str],
      rrf_k: int = 60,
      top_n: int = 15,
  ) -> list[dict]:
    """Merge dense and sparse rankings via Reciprocal Rank Fusion (RRF)."""
    rrf_scores: dict[str, float] = {}
    hit_sources: dict[str, list[str]] = {}

    for rank, cid in enumerate(dense_ids, start=1):
      rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
      hit_sources.setdefault(cid, []).append(f"Vector#{rank}")

    for rank, cid in enumerate(bm25_ids, start=1):
      rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
      hit_sources.setdefault(cid, []).append(f"BM25#{rank}")

    sorted_ids = sorted(
        rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True
    )[:top_n]

    fused_candidates: list[dict] = []
    for cid in sorted_ids:
      chunk = self.chunk_lookup.get(cid)
      if not chunk:
        continue
      fused_candidates.append({
          "chunk_id": cid,
          "text": chunk["text"],
          "source_file": chunk["metadata"]["source_file"],
          "page_number": chunk["metadata"]["page_number"],
          "rrf_score": round(rrf_scores[cid], 5),
          "origin": "+".join(hit_sources[cid]),
      })
    return fused_candidates

  def retrieve_and_rerank(
      self, query: str, candidate_k: int = 20, final_k: int = 4
  ) -> list[dict]:
    """Run Hybrid Search -> RRF Fusion -> Cross-Encoder Reranking."""
    dense_ids = self._dense_search(query, top_k=candidate_k)
    bm25_ids = self._bm25_search(query, top_k=candidate_k)
    fused_candidates = self._reciprocal_rank_fusion(
        dense_ids, bm25_ids, rrf_k=60, top_n=15
    )

    if not fused_candidates:
      return []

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

    reranked_results = self.reranker.rerank(
        RerankRequest(query=query, passages=passages)
    )

    final_chunks: list[dict] = []
    for res in reranked_results[:final_k]:
      final_chunks.append({
          "chunk_id": res["id"],
          "text": res["text"],
          "source_file": res["meta"]["source_file"],
          "page_number": res["meta"]["page_number"],
          "origin": res["meta"]["origin"],
          "rerank_score": round(float(res["score"]), 4),
      })
    return final_chunks

  def build_context_block(self, chunks: list[dict]) -> str:
    """Format top reranked chunks with explicit source/page headers."""
    formatted_sections = []
    for idx, chunk in enumerate(chunks, start=1):
      header = (
          f"--- Excerpt {idx} | Source: {chunk['source_file']}, "
          f"Page {chunk['page_number']} ---"
      )
      formatted_sections.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(formatted_sections)

  def _generate_with_fallback(self, user_prompt: str) -> tuple[str, str]:
    """Try each model in FALLBACK_MODELS until one succeeds."""
    last_error = None
    for model_name in FALLBACK_MODELS:
      try:
        response = self.llm_client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.1,
            ),
        )
        return response.text, model_name
      except errors.APIError as err:
        if err.code in {429, 500, 502, 503, 504}:
          print(
              f"  [!] {model_name} unavailable (HTTP {err.code}). Switching to"
              " fallback..."
          )
          last_error = err
          continue
        raise

    raise RuntimeError(
        f"All fallback models are temporarily unavailable. Last error: {last_error}"
    )

  def ask(self, query: str, final_k: int = 4) -> str:
    """Execute end-to-end Hybrid + Reranked RAG."""
    chunks = self.retrieve_and_rerank(query, candidate_k=20, final_k=final_k)

    print("\n" + "=" * 78)
    print(f"RERANKED TOP {len(chunks)} CHUNKS (FROM 20 VECTOR + 20 BM25):")
    for i, c in enumerate(chunks, start=1):
      snippet = c["text"][:125].replace("\n", " ")
      print(
          f"  [{i}] Rerank: {c['rerank_score']:.4f} | Origin: {c['origin']:<18} "
          f"| {c['source_file']} (p. {c['page_number']}) -> {snippet}..."
      )
    print("=" * 78)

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
  rag = HybridRAG()
  print("\nProduction Hybrid RAG ready! Type 'exit' to quit.\n")

  while True:
    user_query = input("Ask Britannica (1926): ").strip()
    if not user_query:
      continue
    if user_query.lower() in {"exit", "quit"}:
      break

    answer = rag.ask(user_query, final_k=4)
    print(f"\nANSWER:\n{answer}\n")