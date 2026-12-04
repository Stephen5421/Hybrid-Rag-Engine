from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import pickle
import re
import sys
import time
import chromadb
from flashrank import Ranker, RerankRequest
import numpy as np
from scipy import sparse
from sentence_transformers import SentenceTransformer
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
  sys.path.insert(0, str(SRC_DIR))

from corpus_config import (
    CHROMA_DIR,
    CHUNKS_PATH,
    COLLECTION_NAME,
    DOMAIN_INFO,
    EMBED_MODEL_NAME,
    FAST_RERANK_MODEL,
    RERANK_CACHE_DIR,
    SPARSE_BM25_CACHE,
    STAGE2_BM25_CACHE,
    STAGE2_CHILDREN_PATH,
    STAGE2_COLLECTION_NAME,
    STAGE2_PARENTS_PATH,
    build_system_prompt,
)
from llm_router import LLMRouter
from query_intelligence import build_query_plan, evaluate_and_correct_retrieval
from structured_store import execute_readonly_sql, get_catalog_summary

TOKEN_PATTERN = re.compile(r"\b\w+\b")
CROSS_REF_PATTERN = re.compile(r"\b[A-Z]{2,}(?:\s+[A-Z]{2,}){1,3}\b")


def tokenize(text: str) -> list[str]:
  return TOKEN_PATTERN.findall(text.lower())


def _compute_corpus_signature(chunks: list[dict]) -> str:
  h = hashlib.sha1()
  h.update(str(len(chunks)).encode("utf-8"))
  for chunk in chunks:
    h.update(chunk["chunk_id"].encode("utf-8"))
  return h.hexdigest()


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

  def search(
      self,
      query: str,
      top_k: int = 15,
      doc_mask: np.ndarray | None = None,
  ) -> list[str]:
    term_ids = [
        self.vocab[tok] for tok in set(tokenize(query)) if tok in self.vocab
    ]
    if not term_ids:
      return []

    scores = np.asarray(self.weight_matrix[:, term_ids].sum(axis=1)).ravel()
    if doc_mask is not None:
      scores = np.where(doc_mask, scores, 0.0)

    positive_count = int(np.count_nonzero(scores > 0))
    if positive_count == 0:
      return []

    k = min(top_k, positive_count)
    top_indices = np.argpartition(scores, -k)[-k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
    return [self.chunk_ids[i] for i in top_indices]


class FastHybridRAG:
  """Low-latency CPU Hybrid RAG supporting Stage 1 flat and Stage 2 Parent-Child retrieval."""

  def __init__(self) -> None:
    if not CHROMA_DIR.exists() or not CHUNKS_PATH.exists():
      raise FileNotFoundError(
          "Missing ChromaDB index or processed_chunks.json. Run Steps 1 and 2"
          " first."
      )

    self.llm_router = LLMRouter()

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
    self.bm25 = self._load_or_build_sparse_bm25(
        self.chunks, SPARSE_BM25_CACHE
    )
    self._domain_counts, self._domain_masks = self._build_domain_index(
        self.chunks
    )

    # Optional Stage 2 (Structure-Aware Parent-Child) store
    self.stage2_ready = False
    self.stage2_parents: dict[str, dict] = {}
    self.stage2_child_lookup: dict[str, dict] = {}
    self.stage2_collection = None
    self.stage2_bm25: SparseBM25Index | None = None
    self.stage2_domains: set[str] = set()
    self._stage2_domain_masks: dict[str, np.ndarray] = {}
    self._stage1_non_stage2_mask: np.ndarray | None = None
    self._try_load_stage2()
    self.catalog_summary = get_catalog_summary()

    print("3/4 Loading quantized TinyBERT Cross-Encoder reranker...")
    RERANK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    self._rerankers: dict[str, Ranker] = {
        FAST_RERANK_MODEL: Ranker(
            model_name=FAST_RERANK_MODEL, cache_dir=str(RERANK_CACHE_DIR)
        )
    }
    self.reranker = self._rerankers[FAST_RERANK_MODEL]

    print("4/4 Warming up hybrid pipeline...")
    self._executor = ThreadPoolExecutor(max_workers=4)
    _ = self.retrieve_and_rerank("warmup query", candidate_k=5, final_k=2)
    print(f"System initialized & warmed up in {time.perf_counter() - t0:.2f}s.")

  @staticmethod
  def _build_domain_index(
      chunks: list[dict],
  ) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    chunk_domains = np.array(
        [c["metadata"].get("domain", "general") for c in chunks]
    )
    counts = dict(Counter(chunk_domains.tolist()))
    masks = {domain: (chunk_domains == domain) for domain in counts}
    return counts, masks

  def _try_load_stage2(self) -> None:
    """Load Stage 2 Parent-Child artifacts if both Chroma collection and JSONs exist."""
    if not (STAGE2_PARENTS_PATH.exists() and STAGE2_CHILDREN_PATH.exists()):
      return
    try:
      s2_col = self.chroma_client.get_collection(name=STAGE2_COLLECTION_NAME)
      if s2_col.count() == 0:
        return
    except Exception:
      return

    parents_list = json.loads(STAGE2_PARENTS_PATH.read_text(encoding="utf-8"))
    children_list = json.loads(STAGE2_CHILDREN_PATH.read_text(encoding="utf-8"))
    if s2_col.count() < len(children_list):
      return

    self.stage2_parents = {p["parent_id"]: p for p in parents_list}
    self.stage2_child_lookup = {c["chunk_id"]: c for c in children_list}
    self.stage2_collection = s2_col
    self.stage2_bm25 = self._load_or_build_sparse_bm25(
        children_list, STAGE2_BM25_CACHE
    )
    s2_counts, self._stage2_domain_masks = self._build_domain_index(
        children_list
    )
    self.stage2_domains = set(s2_counts.keys())

    s1_domains = np.array(
        [c["metadata"].get("domain", "general") for c in self.chunks]
    )
    self._stage1_non_stage2_mask = ~np.isin(
        s1_domains, list(self.stage2_domains)
    )
    self.stage2_ready = True
    print(
        f"  Loaded Stage 2 Parent-Child store ({len(parents_list)} parents,"
        f" {len(children_list)} children across {sorted(self.stage2_domains)})."
    )

  def get_domain_counts(self) -> dict[str, int]:
    """Return Stage 1 chunk counts keyed by domain."""
    return dict(self._domain_counts)

  def _load_or_build_sparse_bm25(
      self, chunks: list[dict], cache_path: Path
  ) -> SparseBM25Index:
    """Cache raw primitives so pickle works cleanly from any entrypoint."""
    corpus_sig = _compute_corpus_signature(chunks)

    if cache_path.exists():
      try:
        with cache_path.open("rb") as f:
          cached = pickle.load(f)
        if (
            isinstance(cached, dict)
            and cached.get("num_chunks") == len(chunks)
            and cached.get("corpus_sig") == corpus_sig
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
        print(f"  [!] Rebuilding BM25 cache at {cache_path.name}...")

    print(f"  Building vectorized CSC-BM25 matrix ({cache_path.name})...")
    index = SparseBM25Index.build(chunks)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
      pickle.dump(
          {
              "num_chunks": len(chunks),
              "corpus_sig": corpus_sig,
              "vocab": index.vocab,
              "weight_matrix": index.weight_matrix,
              "chunk_ids": index.chunk_ids,
          },
          f,
      )
    return index

  def _get_reranker(self, model_name: str = FAST_RERANK_MODEL) -> Ranker:
    """Lazy-load and cache FlashRank reranker models (TinyBERT or MiniLM)."""
    if model_name not in self._rerankers:
      print(f"  Loading FlashRank reranker '{model_name}'...")
      self._rerankers[model_name] = Ranker(
          model_name=model_name, cache_dir=str(RERANK_CACHE_DIR)
      )
    return self._rerankers[model_name]

  @staticmethod
  def _is_index_noise(item: dict) -> bool:
    """Skip back-of-book index pages (p.612+) in animal-encyclopedia.pdf."""
    return (
        item.get("source_file") == "animal-encyclopedia.pdf"
        and int(item.get("page_number", 0)) >= 612
    )

  def _expand_astronomy_cross_refs(
      self, chunks: list[dict], max_hops: int = 1
  ) -> tuple[list[dict], list[str], float]:
    """Follow 1-hop ALL-CAPS cross-references in Astronomy chunks via CSC-BM25."""
    t0 = time.perf_counter()
    if not (self.stage2_ready and self.stage2_bm25):
      return [], [], 0.0

    astro_chunks = [c for c in chunks if c.get("domain") == "astronomy"]
    if not astro_chunks:
      return [], [], 0.0

    seen_ids = {c["chunk_id"] for c in chunks}
    seen_titles = {
        (c.get("section_title") or "").lower() for c in chunks if c.get("section_title")
    }
    candidates: list[str] = []
    for c in astro_chunks[:2]:
      for match in CROSS_REF_PATTERN.findall(c["text"]):
        norm = re.sub(r"\s+", " ", match).strip()
        if (
            len(norm) >= 6
            and norm.lower() not in seen_titles
            and norm not in candidates
        ):
          candidates.append(norm)

    if not candidates:
      return [], [], round((time.perf_counter() - t0) * 1000.0, 1)

    s2_astro_mask = self._stage2_domain_masks.get("astronomy")
    hop_chunks: list[dict] = []
    followed_terms: list[str] = []

    for term in candidates[:4]:
      if len(hop_chunks) >= max_hops:
        break
      child_ids = self.stage2_bm25.search(
          term, top_k=3, doc_mask=s2_astro_mask
      )
      for cid in child_ids:
        child = self.stage2_child_lookup.get(cid)
        if not child:
          continue
        pid = child["metadata"].get("parent_id")
        if not pid or pid in seen_ids or pid not in self.stage2_parents:
          continue
        parent = self.stage2_parents[pid]
        seen_ids.add(pid)
        followed_terms.append(term)
        hop_chunks.append({
            "chunk_id": pid,
            "text": parent["text"],
            "source_file": parent["metadata"]["source_file"],
            "page_number": parent["metadata"]["page_number"],
            "domain": parent["metadata"]["domain"],
            "domain_label": parent["metadata"]["domain_label"],
            "section_title": parent["metadata"].get("section_title"),
            "retrieval_level": f"Cross-Ref Hop ({term})",
            "origin": f"CrossRef({term})",
            "rerank_score": round(
                max(0.15, astro_chunks[0]["rerank_score"] * 0.9), 4
            ),
        })
        break

    return hop_chunks, followed_terms, round((time.perf_counter() - t0) * 1000.0, 1)

  @staticmethod
  def _normalize_domain(domain: str | None) -> str | None:
    if not domain or domain in ("all", "auto"):
      return None
    return domain

  def _encode_query(self, query: str) -> list[list[float]]:
    query_vec = self._query_vec_cache.get(query)
    if query_vec is None:
      query_vec = self.embed_model.encode(
          [query], normalize_embeddings=True
      ).tolist()
      if len(self._query_vec_cache) > 256:
        self._query_vec_cache.clear()
      self._query_vec_cache[query] = query_vec
    return query_vec

  def _dense_search_store(
      self,
      collection,
      query: str,
      top_k: int = 15,
      where: dict | None = None,
  ) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    query_vec = self._encode_query(query)
    query_kwargs = {"query_embeddings": query_vec, "n_results": top_k}
    if where:
      query_kwargs["where"] = where
    results = collection.query(**query_kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ids = results["ids"][0] if results["ids"] else []
    return ids, elapsed_ms

  def _sparse_search_store(
      self,
      bm25: SparseBM25Index,
      query: str,
      top_k: int = 15,
      doc_mask: np.ndarray | None = None,
  ) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    ids = bm25.search(query, top_k=top_k, doc_mask=doc_mask)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ids, elapsed_ms

  @staticmethod
  def _fuse_rankings(
      ranked_lists: list[tuple[str, list[str], dict[str, dict]]],
      rrf_k: int = 60,
      top_n: int = 10,
      stream_weights: dict[str, float] | None = None,
  ) -> list[dict]:
    """Merge (label, id_list, lookup) streams with optional Data-Aware weighted RRF."""
    rrf_scores: dict[str, float] = {}
    hit_sources: dict[str, list[str]] = {}
    item_lookup: dict[str, dict] = {}

    for label, ids, lookup in ranked_lists:
      weight = (stream_weights or {}).get(label, 0.5)
      for rank, cid in enumerate(ids, start=1):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + weight / (rrf_k + rank)
        hit_sources.setdefault(cid, []).append(f"{label}#{rank}")
        if cid not in item_lookup and cid in lookup:
          item_lookup[cid] = lookup[cid]

    sorted_ids = sorted(
        rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True
    )[:top_n]

    fused: list[dict] = []
    for cid in sorted_ids:
      chunk = item_lookup.get(cid)
      if not chunk:
        continue
      meta = chunk["metadata"]
      fused.append({
          "chunk_id": cid,
          "text": chunk["text"],
          "source_file": meta["source_file"],
          "page_number": meta["page_number"],
          "domain": meta.get("domain", "general"),
          "domain_label": meta.get("domain_label", "General Reference"),
          "parent_id": meta.get("parent_id"),
          "section_title": meta.get("section_title"),
          "origin": "+".join(hit_sources[cid]),
      })
    return fused

  def retrieve_and_rerank(
      self,
      query: str,
      candidate_k: int = 15,
      final_k: int = 4,
      domain: str | None = None,
      use_parent_child: bool = False,
      vector_query: str | None = None,
      reranker_model: str = FAST_RERANK_MODEL,
      exclude_index_pages: bool = True,
  ) -> tuple[list[dict], dict[str, float]]:
    """Run parallel Hybrid Search -> RRF -> Cross-Encoder Rerank, with optional Small-to-Big."""
    domain_filter = self._normalize_domain(domain)
    dense_query = vector_query or query
    t_total = time.perf_counter()

    use_s2 = bool(use_parent_child and self.stage2_ready)
    ranked_lists: list[tuple[str, list[str], dict[str, dict]]] = []
    dense_ms_list: list[float] = []
    bm25_ms_list: list[float] = []

    if not use_s2:
      where = {"domain": domain_filter} if domain_filter else None
      s1_mask = self._domain_masks.get(domain_filter) if domain_filter else None
      if domain_filter and s1_mask is None:
        return [], {
            "dense_ms": 0.0,
            "bm25_ms": 0.0,
            "fuse_ms": 0.0,
            "rerank_ms": 0.0,
            "total_ms": 0.0,
        }
      f_d = self._executor.submit(
          self._dense_search_store,
          self.collection,
          dense_query,
          candidate_k,
          where,
      )
      f_s = self._executor.submit(
          self._sparse_search_store, self.bm25, query, candidate_k, s1_mask
      )
      d_ids, d_ms = f_d.result()
      s_ids, s_ms = f_s.result()
      dense_ms_list.append(d_ms)
      bm25_ms_list.append(s_ms)
      ranked_lists.extend([
          ("Vec", d_ids, self.chunk_lookup),
          ("BM25", s_ids, self.chunk_lookup),
      ])
      top_n_rrf = 8
    else:
      futures = []
      need_s2 = domain_filter is None or domain_filter in self.stage2_domains
      need_s1 = domain_filter is None or domain_filter not in self.stage2_domains

      if need_s2:
        s2_where = {"domain": domain_filter} if domain_filter else None
        s2_mask = (
            self._stage2_domain_masks.get(domain_filter)
            if domain_filter
            else None
        )
        futures.append((
            "S2Vec",
            self.stage2_child_lookup,
            self._executor.submit(
                self._dense_search_store,
                self.stage2_collection,
                dense_query,
                candidate_k,
                s2_where,
            ),
            True,
        ))
        futures.append((
            "S2BM25",
            self.stage2_child_lookup,
            self._executor.submit(
                self._sparse_search_store,
                self.stage2_bm25,
                query,
                candidate_k,
                s2_mask,
            ),
            False,
        ))

      if need_s1:
        if domain_filter:
          s1_where = {"domain": domain_filter}
          s1_mask = self._domain_masks.get(domain_filter)
        else:
          s1_where = {"domain": {"$nin": list(self.stage2_domains)}}
          s1_mask = self._stage1_non_stage2_mask
        if domain_filter is None or s1_mask is not None:
          futures.append((
              "Vec",
              self.chunk_lookup,
              self._executor.submit(
                  self._dense_search_store,
                  self.collection,
                  dense_query,
                  candidate_k,
                  s1_where,
              ),
              True,
          ))
          futures.append((
              "BM25",
              self.chunk_lookup,
              self._executor.submit(
                  self._sparse_search_store,
                  self.bm25,
                  query,
                  candidate_k,
                  s1_mask,
              ),
              False,
          ))

      for label, lookup, fut, is_dense in futures:
        ids, ms = fut.result()
        (dense_ms_list if is_dense else bm25_ms_list).append(ms)
        ranked_lists.append((label, ids, lookup))
      top_n_rrf = 14

    t_fuse = time.perf_counter()
    dom_profile = DOMAIN_INFO.get(domain_filter or "general", DOMAIN_INFO["general"])
    d_w = dom_profile.get("dense_weight", 0.5)
    s_w = dom_profile.get("sparse_weight", 0.5)
    stream_weights = {
        "Vec": d_w,
        "S2Vec": d_w,
        "BM25": s_w,
        "S2BM25": s_w,
    }
    fused_candidates = self._fuse_rankings(
        ranked_lists, rrf_k=60, top_n=top_n_rrf, stream_weights=stream_weights
    )
    if exclude_index_pages:
      fused_candidates = [
          c for c in fused_candidates if not self._is_index_noise(c)
      ]
    fuse_ms = (time.perf_counter() - t_fuse) * 1000.0

    dense_ms = max(dense_ms_list, default=0.0)
    bm25_ms = max(bm25_ms_list, default=0.0)

    if not fused_candidates:
      return [], {
          "dense_ms": round(dense_ms, 1),
          "bm25_ms": round(bm25_ms, 1),
          "fuse_ms": round(fuse_ms, 2),
          "rerank_ms": 0.0,
          "total_ms": round((time.perf_counter() - t_total) * 1000.0, 1),
      }

    t_rerank = time.perf_counter()
    passages = [
        {
            "id": item["chunk_id"],
            "text": item["text"],
            "meta": {
                "source_file": item["source_file"],
                "page_number": item["page_number"],
                "domain": item["domain"],
                "domain_label": item["domain_label"],
                "parent_id": item["parent_id"],
                "section_title": item["section_title"],
                "origin": item["origin"],
            },
        }
        for item in fused_candidates
    ]
    reranker = self._get_reranker(reranker_model)
    reranked = reranker.rerank(
        RerankRequest(query=query, passages=passages)
    )
    rerank_ms = (time.perf_counter() - t_rerank) * 1000.0

    final_chunks: list[dict] = []
    seen_parents: set[str] = set()

    for res in reranked:
      meta = res["meta"]
      parent_id = meta.get("parent_id")
      if use_s2 and parent_id and parent_id in self.stage2_parents:
        if parent_id in seen_parents:
          continue
        seen_parents.add(parent_id)
        parent = self.stage2_parents[parent_id]
        final_chunks.append({
            "chunk_id": parent_id,
            "text": parent["text"],
            "source_file": parent["metadata"]["source_file"],
            "page_number": parent["metadata"]["page_number"],
            "domain": parent["metadata"]["domain"],
            "domain_label": parent["metadata"]["domain_label"],
            "section_title": parent["metadata"].get("section_title"),
            "matched_child": res["text"],
            "retrieval_level": "Parent-Child (Small-to-Big)",
            "origin": meta["origin"],
            "rerank_score": round(float(res["score"]), 4),
        })
      else:
        cid = res["id"]
        if cid in seen_parents:
          continue
        seen_parents.add(cid)
        final_chunks.append({
            "chunk_id": cid,
            "text": res["text"],
            "source_file": meta["source_file"],
            "page_number": meta["page_number"],
            "domain": meta["domain"],
            "domain_label": meta["domain_label"],
            "section_title": meta.get("section_title"),
            "retrieval_level": "Flat Chunk",
            "origin": meta["origin"],
            "rerank_score": round(float(res["score"]), 4),
        })

      if len(final_chunks) >= final_k:
        break

    timings = {
        "dense_ms": round(dense_ms, 1),
        "bm25_ms": round(bm25_ms, 1),
        "fuse_ms": round(fuse_ms, 2),
        "rerank_ms": round(rerank_ms, 1),
        "total_ms": round((time.perf_counter() - t_total) * 1000.0, 1),
    }
    return final_chunks, timings

  def _execute_sql_strategy(
      self, plan: dict, final_k: int
  ) -> tuple[list[dict], dict]:
    """Run read-only SQL against facts.db and optionally hydrate parent sections."""
    t0 = time.perf_counter()
    sql_query = plan.get("sql_query") or ""
    cols, rows, err = execute_readonly_sql(sql_query, max_rows=20)
    sql_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    sql_info = {
        "sql_query": sql_query,
        "columns": cols,
        "rows": rows,
        "row_count": len(rows),
        "error": err,
        "sql_ms": sql_ms,
        "fallback": False,
    }
    if err or not rows:
      sql_info["fallback"] = True
      return [], sql_info

    # Format structured SQL table summary as grounded excerpt
    lines = []
    for idx, r in enumerate(rows, start=1):
      src = r.get("source_file", "facts.db")
      pg = r.get("page_number")
      cite = f" [{src}, Page {pg}]" if pg else ""
      kv = ", ".join(
          f"{k}={v}"
          for k, v in r.items()
          if v not in (None, "")
          and k not in ("parent_id", "summary_snippet", "source_file", "page_number")
      )
      lines.append(f"{idx}. {kv}{cite}")

    first_src = rows[0].get("source_file", "animal-encyclopedia.pdf")
    first_pg = int(rows[0].get("page_number") or 1)
    sql_domain = "astronomy" if "Astronomy" in str(first_src) else "zoology"
    summary_chunk = {
        "chunk_id": "sql_summary_0",
        "text": (
            f"Structured SQL Query Results ({len(rows)} matching records):\n"
            + "\n".join(lines)
        ),
        "source_file": first_src,
        "page_number": first_pg,
        "domain": sql_domain,
        "domain_label": DOMAIN_INFO[sql_domain]["label"],
        "section_title": f"SQL Aggregate ({len(rows)} rows)",
        "retrieval_level": "Structured SQL (facts.db)",
        "origin": "SQLite(facts.db)",
        "rerank_score": 1.0,
    }

    chunks: list[dict] = [summary_chunk]
    if plan.get("strategy") == "sql_then_rag":
      seen_pids: set[str] = set()
      for r in rows:
        pid = r.get("parent_id")
        if pid and pid in self.stage2_parents and pid not in seen_pids:
          seen_pids.add(pid)
          parent = self.stage2_parents[pid]
          chunks.append({
              "chunk_id": pid,
              "text": parent["text"],
              "source_file": parent["metadata"]["source_file"],
              "page_number": parent["metadata"]["page_number"],
              "domain": parent["metadata"]["domain"],
              "domain_label": parent["metadata"]["domain_label"],
              "section_title": parent["metadata"].get("section_title"),
              "retrieval_level": "SQL -> Parent Section (Small-to-Big)",
              "origin": "SQLite->Parent",
              "rerank_score": 0.99,
          })
          if len(chunks) >= final_k + 1:
            break

    return chunks, sql_info

  def retrieve_intelligent(
      self,
      query: str,
      candidate_k: int = 15,
      final_k: int = 4,
      domain: str | None = None,
      auto_route: bool = False,
      transform_mode: str = "none",
      use_parent_child: bool = True,
      reranker_model: str = FAST_RERANK_MODEL,
      enable_cross_ref: bool = False,
      exclude_index_pages: bool = True,
      chat_history: list[dict] | None = None,
      use_history: bool = True,
      enable_crag: bool = True,
      min_rerank_score: float = 0.15,
      enable_data_aware: bool = True,
  ) -> tuple[list[dict], dict]:
    """Data-Aware + Stage 3+4 orchestrator: Strategy -> SQL/Hybrid -> CRAG -> Cross-Ref."""
    t_all = time.perf_counter()
    plan = build_query_plan(
        self.llm_router,
        query=query,
        transform_mode=transform_mode,
        auto_route=auto_route,
        manual_domain=domain,
        chat_history=chat_history,
        use_history=use_history,
        enable_data_aware=enable_data_aware,
        catalog_summary=self.catalog_summary if enable_data_aware else None,
    )

    # 1. Data-Aware Catalog Refusal (0 embedding/rerank/LLM calls)
    if enable_data_aware and plan.get("strategy") == "catalog_refusal":
      total_ms = round((time.perf_counter() - t_all) * 1000.0, 1)
      return [], {
          "plan": plan,
          "sql": None,
          "crag": {
              "enabled": enable_crag,
              "triggered": False,
              "verdict": "CATALOG_REFUSAL",
              "reason": plan.get("reasoning", "Outside corpus coverage."),
              "initial_top_score": 0.0,
              "final_top_score": 0.0,
              "corrective_query": None,
              "broadened": False,
              "crag_ms": 0.0,
          },
          "timings": {
              "plan_ms": plan["plan_ms"],
              "sql_ms": 0.0,
              "dense_ms": 0.0,
              "bm25_ms": 0.0,
              "rerank_ms": 0.0,
              "crag_ms": 0.0,
              "cross_ref_ms": 0.0,
              "total_ms": total_ms,
          },
          "cross_refs": [],
          "reranker_model": reranker_model,
      }

    # 2. Data-Aware SQL / SQL-then-RAG Execution
    sql_info = None
    if enable_data_aware and plan.get("strategy") in (
        "sql_aggregate",
        "sql_then_rag",
    ):
      sql_chunks, sql_info = self._execute_sql_strategy(plan, final_k=final_k)
      if sql_chunks:
        total_ms = round((time.perf_counter() - t_all) * 1000.0, 1)
        return sql_chunks, {
            "plan": plan,
            "sql": sql_info,
            "crag": {
                "enabled": enable_crag,
                "triggered": False,
                "verdict": "SQL_DIRECT",
                "reason": (
                    f"Answered via facts.db ({sql_info['row_count']} rows)."
                ),
                "initial_top_score": 1.0,
                "final_top_score": 1.0,
                "corrective_query": None,
                "broadened": False,
                "crag_ms": 0.0,
            },
            "timings": {
                "plan_ms": plan["plan_ms"],
                "sql_ms": sql_info["sql_ms"],
                "dense_ms": 0.0,
                "bm25_ms": 0.0,
                "rerank_ms": 0.0,
                "crag_ms": 0.0,
                "cross_ref_ms": 0.0,
                "total_ms": total_ms,
            },
            "cross_refs": [],
            "reranker_model": reranker_model,
        }
    sub_queries = plan["search_queries"]
    per_stream_k = max(2, (final_k + len(sub_queries) - 1) // len(sub_queries))

    stream_results: list[tuple[list[dict], dict[str, float]]] = []
    if len(sub_queries) == 1:
      sq = sub_queries[0]
      stream_results.append(
          self.retrieve_and_rerank(
              sq["query"],
              candidate_k=candidate_k,
              final_k=final_k,
              domain=sq["domain"],
              use_parent_child=use_parent_child,
              vector_query=sq["vector_query"],
              reranker_model=reranker_model,
              exclude_index_pages=exclude_index_pages,
          )
      )
    else:
      futs = [
          self._executor.submit(
              self.retrieve_and_rerank,
              sq["query"],
              candidate_k,
              max(per_stream_k, 3),
              sq["domain"],
              use_parent_child,
              sq["vector_query"],
              reranker_model,
              exclude_index_pages,
          )
          for sq in sub_queries
      ]
      stream_results = [f.result() for f in futs]

    # Balanced round-robin merge across sub-queries so every domain/sub-query is represented
    merged: list[dict] = []
    seen_ids: set[str] = set()
    max_len = max((len(chunks) for chunks, _ in stream_results), default=0)
    for pos in range(max_len):
      for chunks, _ in stream_results:
        if pos < len(chunks):
          c = chunks[pos]
          if c["chunk_id"] not in seen_ids:
            seen_ids.add(c["chunk_id"])
            merged.append(c)
          if len(merged) >= final_k:
            break
      if len(merged) >= final_k:
        break

    merged.sort(key=lambda c: c["rerank_score"], reverse=True)

    # Stage 4: Corrective RAG (CRAG) check when retrieval score is low or borderline (< 0.40)
    initial_top = max((c["rerank_score"] for c in merged), default=0.0)
    crag_trace = {
        "enabled": enable_crag,
        "triggered": False,
        "verdict": "CORRECT" if initial_top >= 0.40 else "SKIPPED",
        "reason": "High confidence retrieval.",
        "initial_top_score": initial_top,
        "final_top_score": initial_top,
        "corrective_query": None,
        "broadened": False,
        "crag_ms": 0.0,
    }
    if enable_crag and (not merged or initial_top < max(0.40, min_rerank_score)):
      t_crag = time.perf_counter()
      eval_res = evaluate_and_correct_retrieval(
          self.llm_router,
          standalone_query=plan["standalone_query"],
          chunks=merged,
          current_domains=plan["target_domains"],
      )
      crag_trace["verdict"] = eval_res["verdict"]
      crag_trace["reason"] = eval_res["reason"]

      should_retry = (
          eval_res["verdict"] in ("AMBIGUOUS", "INCORRECT")
          or initial_top < min_rerank_score
      )
      if should_retry:
        crag_trace["triggered"] = True
        corr_q = eval_res["corrective_query"]
        crag_trace["corrective_query"] = corr_q
        locked_manual = domain not in (None, "", "all", "auto")
        if eval_res["broaden_domain"] and not locked_manual:
          retry_domain = None
          crag_trace["broadened"] = True
        else:
          retry_domain = (
              plan["target_domains"][0]
              if len(plan["target_domains"]) == 1
              and plan["target_domains"][0] != "all"
              else None
          )
        retry_chunks, retry_timings = self.retrieve_and_rerank(
            corr_q,
            candidate_k=candidate_k,
            final_k=final_k,
            domain=retry_domain,
            use_parent_child=use_parent_child,
            vector_query=corr_q,
            reranker_model=reranker_model,
            exclude_index_pages=exclude_index_pages,
        )
        stream_results.append((retry_chunks, retry_timings))
        retry_top = max(
            (c["rerank_score"] for c in retry_chunks), default=0.0
        )
        if retry_chunks and (
            retry_top > initial_top or eval_res["verdict"] == "INCORRECT"
        ):
          merged = retry_chunks
          crag_trace["final_top_score"] = retry_top
      crag_trace["crag_ms"] = round((time.perf_counter() - t_crag) * 1000.0, 1)

    cross_refs: list[str] = []
    cross_ref_ms = 0.0
    if enable_cross_ref and merged:
      hop_chunks, cross_refs, cross_ref_ms = self._expand_astronomy_cross_refs(
          merged, max_hops=1
      )
      merged.extend(hop_chunks)

    timings = {
        "plan_ms": plan["plan_ms"],
        "sql_ms": sql_info["sql_ms"] if sql_info else 0.0,
        "dense_ms": round(
            max((t["dense_ms"] for _, t in stream_results), default=0.0), 1
        ),
        "bm25_ms": round(
            max((t["bm25_ms"] for _, t in stream_results), default=0.0), 1
        ),
        "rerank_ms": round(
            max((t["rerank_ms"] for _, t in stream_results), default=0.0), 1
        ),
        "crag_ms": crag_trace["crag_ms"],
        "cross_ref_ms": cross_ref_ms,
        "total_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
    }
    telemetry = {
        "plan": plan,
        "sql": sql_info,
        "crag": crag_trace,
        "timings": timings,
        "cross_refs": cross_refs,
        "reranker_model": reranker_model,
    }
    return merged, telemetry

  def build_context_block(self, chunks: list[dict]) -> str:
    sections = []
    for idx, chunk in enumerate(chunks, start=1):
      domain_tag = chunk.get("domain", "general")
      era_tag = DOMAIN_INFO.get(domain_tag, {}).get("era", "unknown")
      sec = (
          f" | Section: {chunk['section_title']}"
          if chunk.get("section_title")
          else ""
      )
      header = (
          f"--- Excerpt {idx} | Domain: {domain_tag} | Era: {era_tag}{sec} |"
          f" Source: {chunk['source_file']}, Page {chunk['page_number']} ---"
      )
      sections.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(sections)

  def _generate_with_fallback(
      self, user_prompt: str, domain: str | None = None
  ) -> tuple[str, str]:
    system_prompt = build_system_prompt(self._normalize_domain(domain))
    return self.llm_router.generate(user_prompt, system_prompt)

  def ask(
      self,
      query: str,
      final_k: int = 4,
      min_rerank_score: float = 0.15,
      domain: str | None = None,
      use_parent_child: bool = False,
  ) -> str:
    domain_filter = self._normalize_domain(domain)
    chunks, timings = self.retrieve_and_rerank(
        query,
        candidate_k=15,
        final_k=final_k,
        domain=domain_filter,
        use_parent_child=use_parent_child,
    )

    mode_label = (
        "Stage 2 Parent-Child"
        if (use_parent_child and self.stage2_ready)
        else "Stage 1 Flat"
    )
    print("\n" + "=" * 90)
    print(
        f"MODE: {mode_label} | DOMAIN: {domain_filter or 'all'} | LATENCY:"
        f" {timings['total_ms']} ms "
        f"(Vec: {timings['dense_ms']} ms | BM25: {timings['bm25_ms']} ms | "
        f"Rerank: {timings['rerank_ms']} ms)"
    )
    for i, c in enumerate(chunks, start=1):
      snippet = c["text"][:95].replace("\n", " ")
      sec = f"[{c['section_title']}] " if c.get("section_title") else ""
      print(
          f"  [{i}] Rerank: {c['rerank_score']:.4f} | {c['domain']:<12} |"
          f" {c['origin']:<16} | {c['source_file']} (p. {c['page_number']})"
          f" -> {sec}{snippet}..."
      )
    print("=" * 90)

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

    answer_text, used_model = self._generate_with_fallback(
        user_prompt, domain=domain_filter
    )
    print(f"[Generated by: {used_model}]")
    return answer_text


if __name__ == "__main__":
  rag = FastHybridRAG()
  counts = rag.get_domain_counts()
  print("\nFast Hybrid RAG ready! Loaded domains:")
  for dom, cnt in counts.items():
    label = DOMAIN_INFO.get(dom, {}).get("label", dom)
    print(f"  - {dom}: {cnt} chunks ({label})")
  print(
      f"Stage 2 Parent-Child ready: {rag.stage2_ready}"
      + (f" ({sorted(rag.stage2_domains)})" if rag.stage2_ready else "")
  )
  print(
      "Tip: prefix with '@zoology ', '@astronomy ', '@history_1926 ', or '@s1 '"
      " to override, 'clear' to reset memory, or 'exit'.\n"
  )

  history: list[dict] = []
  while True:
    user_query = input("Ask Multi-Encyclopedia RAG: ").strip()
    if not user_query:
      continue
    if user_query.lower() in {"exit", "quit"}:
      break
    if user_query.lower() == "clear":
      history.clear()
      print("Conversation history cleared.\n")
      continue

    selected_domain = None
    auto_route = True
    use_s2 = rag.stage2_ready
    while user_query.startswith("@"):
      prefix, _, rest = user_query[1:].partition(" ")
      if prefix == "s2" and rest.strip():
        use_s2 = True
        user_query = rest.strip()
      elif prefix == "s1" and rest.strip():
        use_s2 = False
        user_query = rest.strip()
      elif prefix in counts and rest.strip():
        selected_domain = prefix
        auto_route = False
        user_query = rest.strip()
      else:
        break

    chunks, tel = rag.retrieve_intelligent(
        user_query,
        final_k=4,
        domain=selected_domain,
        auto_route=auto_route,
        transform_mode="rewrite",
        use_parent_child=use_s2,
        chat_history=history,
        use_history=True,
        enable_crag=True,
    )
    top_score = max((c["rerank_score"] for c in chunks), default=0.0)
    plan = tel["plan"]
    crag = tel["crag"]
    print(
        f"[Plan] standalone={plan['standalone_query']!r} | routed={plan['target_domains']}"
        f" | crag={crag['verdict']} (triggered={crag['triggered']})"
    )
    if not chunks or top_score < 0.15:
      answer = (
          "The provided excerpts do not contain information to answer this"
          " question."
      )
    else:
      routed = plan["target_domains"]
      gen_dom = routed[0] if len(routed) == 1 and routed[0] != "all" else None
      ctx = rag.build_context_block(chunks)
      prompt = (
          f"Context Excerpts:\n{ctx}\n\n"
          f"Question: {plan['standalone_query']}\n\n"
          "Answer using only the context excerpts above and include inline"
          " citations:"
      )
      answer, used_model = rag._generate_with_fallback(prompt, domain=gen_dom)
      print(f"[Generated by: {used_model}]")

    history.append({"role": "user", "content": user_query})
    history.append({"role": "assistant", "content": answer})
    print(f"\nANSWER:\n{answer}\n")
