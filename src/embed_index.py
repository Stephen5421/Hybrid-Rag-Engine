import argparse
import json
import os
from pathlib import Path
import sys
import chromadb
from sentence_transformers import SentenceTransformer
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
  sys.path.insert(0, str(SRC_DIR))

from corpus_config import (
    CHROMA_DIR,
    CHUNKS_PATH,
    COLLECTION_NAME,
    EMBED_MODEL_NAME,
)


def _fetch_existing_metadatas(
    collection: chromadb.Collection, page_size: int = 5000
) -> dict[str, dict]:
  """Read all existing chunk IDs and metadata from ChromaDB in pages."""
  total = collection.count()
  existing: dict[str, dict] = {}
  for offset in range(0, total, page_size):
    batch = collection.get(
        include=["metadatas"], limit=page_size, offset=offset
    )
    for cid, meta in zip(batch["ids"], batch["metadatas"]):
      existing[cid] = meta or {}
  return existing


def sync_chunks_to_chroma(
    chunks_path: Path,
    collection_name: str,
    chroma_dir: Path = CHROMA_DIR,
    batch_size: int = 64,
    force_rebuild: bool = False,
) -> tuple[chromadb.Collection, SentenceTransformer]:
  """Incrementally sync chunks to a ChromaDB collection."""
  if not chunks_path.exists():
    raise FileNotFoundError(f"Missing {chunks_path}.")

  chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
  if not chunks:
    raise ValueError(f"{chunks_path.name} is empty.")

  print(f"Loading embedding model '{EMBED_MODEL_NAME}' on CPU...")
  torch.set_num_threads(os.cpu_count() or 8)
  model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")

  chroma_dir.mkdir(parents=True, exist_ok=True)
  client = chromadb.PersistentClient(path=str(chroma_dir))

  if force_rebuild:
    try:
      client.delete_collection(name=collection_name)
      print(f"Deleted existing collection '{collection_name}' for rebuild.")
    except Exception:
      pass

  collection = client.get_or_create_collection(
      name=collection_name,
      configuration={"hnsw": {"space": "cosine"}},
  )

  existing_meta = _fetch_existing_metadatas(collection)
  target_by_id = {item["chunk_id"]: item for item in chunks}

  stale_ids = [cid for cid in existing_meta if cid not in target_by_id]
  if stale_ids:
    print(f"Removing {len(stale_ids)} stale chunks from '{collection_name}'...")
    for start in range(0, len(stale_ids), 500):
      collection.delete(ids=stale_ids[start : start + 500])

  meta_updates: list[tuple[str, dict]] = []
  new_items: list[dict] = []

  for item in chunks:
    cid = item["chunk_id"]
    meta = item["metadata"]
    if cid not in existing_meta:
      new_items.append(item)
    elif existing_meta[cid] != meta:
      meta_updates.append((cid, meta))

  if meta_updates:
    print(
        f"Backfilling metadata in-place for {len(meta_updates)} existing"
        " chunks (no re-embedding needed)..."
    )
    for start in range(0, len(meta_updates), 500):
      batch = meta_updates[start : start + 500]
      collection.update(
          ids=[x[0] for x in batch],
          metadatas=[x[1] for x in batch],
      )

  if new_items:
    total_new = len(new_items)
    print(
        f"Encoding & saving {total_new} new chunks to '{collection_name}' on"
        f" CPU in batches of {batch_size}..."
    )
    for start in range(0, total_new, batch_size):
      batch = new_items[start : start + batch_size]
      batch_ids = [item["chunk_id"] for item in batch]
      batch_docs = [item["text"] for item in batch]
      batch_metas = [item["metadata"] for item in batch]
      batch_embs = model.encode(
          batch_docs,
          batch_size=batch_size,
          show_progress_bar=False,
          normalize_embeddings=True,
      ).tolist()
      collection.upsert(
          ids=batch_ids,
          documents=batch_docs,
          embeddings=batch_embs,
          metadatas=batch_metas,
      )
      done = min(start + batch_size, total_new)
      if done == total_new or (start // batch_size) % 10 == 0:
        print(f"  ...indexed {done}/{total_new} new chunks")
  else:
    print(f"All chunk embeddings are already up to date in '{collection_name}'.")

  print(
      f"\nSynced ChromaDB '{collection_name}': {collection.count()} total"
      f" chunks in:\n{chroma_dir}"
  )
  return collection, model


def build_vector_index(
    chunks_path: Path = CHUNKS_PATH,
    chroma_dir: Path = CHROMA_DIR,
    batch_size: int = 64,
    force_rebuild: bool = False,
) -> tuple[chromadb.Collection, SentenceTransformer]:
  """Incrementally sync Stage 1 chunks to ChromaDB."""
  return sync_chunks_to_chroma(
      chunks_path=chunks_path,
      collection_name=COLLECTION_NAME,
      chroma_dir=chroma_dir,
      batch_size=batch_size,
      force_rebuild=force_rebuild,
  )


def test_retrieval(
    collection: chromadb.Collection,
    model: SentenceTransformer,
    query: str,
    domain: str | None = None,
    top_k: int = 3,
) -> None:
  """Run a semantic search sanity check, optionally filtered by domain."""
  print(f"\n--- Sanity Check Query: '{query}' (domain={domain or 'all'}) ---")
  query_vec = model.encode([query], normalize_embeddings=True).tolist()

  query_kwargs = {
      "query_embeddings": query_vec,
      "n_results": top_k,
      "include": ["documents", "metadatas", "distances"],
  }
  if domain:
    query_kwargs["where"] = {"domain": domain}

  results = collection.query(**query_kwargs)

  for rank, (doc, meta, dist) in enumerate(
      zip(
          results["documents"][0],
          results["metadatas"][0],
          results["distances"][0],
      ),
      start=1,
  ):
    cosine_sim = 1.0 - dist
    preview = doc[:200].replace("\n", " ")
    print(
        f"\n[{rank}] Sim: {cosine_sim:.4f} | domain={meta.get('domain', '?')} |"
        f" {meta['source_file']} (Page {meta['page_number']})"
    )
    print(f"    Preview: {preview}...")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Incremental ChromaDB indexer")
  parser.add_argument(
      "--force",
      action="store_true",
      help="Delete and rebuild the ChromaDB collection from scratch",
  )
  args = parser.parse_args()

  col, embed_model = build_vector_index(force_rebuild=args.force)

  test_retrieval(
      col,
      embed_model,
      query="Tell me about a Lion and its natural habitat in Africa.",
      domain="zoology",
      top_k=3,
  )
  test_retrieval(
      col,
      embed_model,
      query="What is a Dobsonian telescope and field rotation?",
      domain="astronomy",
      top_k=3,
  )
