import argparse
import json
from pathlib import Path
import pickle
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
  sys.path.insert(0, str(SRC_DIR))

from corpus_config import (
    CHROMA_DIR,
    STAGE2_BM25_CACHE,
    STAGE2_CHILDREN_PATH,
    STAGE2_COLLECTION_NAME,
)
from embed_index import sync_chunks_to_chroma
from fast_hybrid_rag import SparseBM25Index, _compute_corpus_signature


def build_stage2_indexes(
    batch_size: int = 64, force_rebuild: bool = False
) -> None:
  """Build Stage 2 child ChromaDB embeddings and CSC-BM25 sparse index."""
  if not STAGE2_CHILDREN_PATH.exists():
    raise FileNotFoundError(
        f"Missing {STAGE2_CHILDREN_PATH}. Run python src\\stage2_chunker.py"
        " first."
    )

  chunks = json.loads(STAGE2_CHILDREN_PATH.read_text(encoding="utf-8"))
  corpus_sig = _compute_corpus_signature(chunks)

  print("Building Stage 2 vectorized CSC-BM25 index...")
  bm25_index = SparseBM25Index.build(chunks)
  STAGE2_BM25_CACHE.parent.mkdir(parents=True, exist_ok=True)
  with STAGE2_BM25_CACHE.open("wb") as f:
    pickle.dump(
        {
            "num_chunks": len(chunks),
            "corpus_sig": corpus_sig,
            "vocab": bm25_index.vocab,
            "weight_matrix": bm25_index.weight_matrix,
            "chunk_ids": bm25_index.chunk_ids,
        },
        f,
    )
  print(f"Saved Stage 2 CSC-BM25 cache -> {STAGE2_BM25_CACHE}")

  sync_chunks_to_chroma(
      chunks_path=STAGE2_CHILDREN_PATH,
      collection_name=STAGE2_COLLECTION_NAME,
      chroma_dir=CHROMA_DIR,
      batch_size=batch_size,
      force_rebuild=force_rebuild,
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Stage 2 child-chunk indexer")
  parser.add_argument(
      "--force",
      action="store_true",
      help="Delete and rebuild Stage 2 Chroma collection from scratch",
  )
  args = parser.parse_args()
  build_stage2_indexes(force_rebuild=args.force)
