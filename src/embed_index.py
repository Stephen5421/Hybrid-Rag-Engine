import json
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

# Anchored to your exact Windows project directory
PROJECT_ROOT = Path(r"C:\Users\steph\Desktop\Interview Practice Projects\RAG")
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed_chunks.json"
CHROMA_DIR = PROJECT_ROOT / "storage" / "chroma_db"

COLLECTION_NAME = "britannica_1926"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"


def build_vector_index(
    chunks_path: Path = CHUNKS_PATH,
    chroma_dir: Path = CHROMA_DIR,
    batch_size: int = 64,
) -> tuple[chromadb.Collection, SentenceTransformer]:
  """Load processed chunks, compute embeddings, and upsert into ChromaDB."""
  if not chunks_path.exists():
    raise FileNotFoundError(
        f"Missing {chunks_path}. Run Step 1 (python src\\ingest.py) first."
    )

  chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
  if not chunks:
    raise ValueError("processed_chunks.json is empty. Check your input PDFs.")

  print(f"Loading embedding model '{EMBED_MODEL_NAME}' on CPU...")
  model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")

  chroma_dir.mkdir(parents=True, exist_ok=True)
  client = chromadb.PersistentClient(path=str(chroma_dir))

  # Configure HNSW index for cosine distance (ChromaDB 1.x+ syntax)
  collection = client.get_or_create_collection(
      name=COLLECTION_NAME,
      configuration={"hnsw": {"space": "cosine"}},
  )

  ids = [item["chunk_id"] for item in chunks]
  documents = [item["text"] for item in chunks]
  metadatas = [item["metadata"] for item in chunks]

  print(f"Encoding {len(documents)} chunks...")
  embeddings = model.encode(
      documents,
      batch_size=batch_size,
      show_progress_bar=True,
      normalize_embeddings=True,
  ).tolist()

  # Upsert in batches so large PDF collections never hit SQLite parameter limits
  for start in range(0, len(ids), batch_size):
    end = start + batch_size
    collection.upsert(
        ids=ids[start:end],
        documents=documents[start:end],
        embeddings=embeddings[start:end],
        metadatas=metadatas[start:end],
    )

  print(
      f"\nIndexed {collection.count()} total chunks into:\n{chroma_dir}"
  )
  return collection, model


def test_retrieval(
    collection: chromadb.Collection,
    model: SentenceTransformer,
    query: str,
    top_k: int = 3,
) -> None:
  """Run a quick semantic search sanity check against the local index."""
  print(f"\n--- Sanity Check Query: '{query}' ---")
  query_vec = model.encode([query], normalize_embeddings=True).tolist()

  results = collection.query(
      query_embeddings=query_vec,
      n_results=top_k,
      include=["documents", "metadatas", "distances"],
  )

  for rank, (doc, meta, dist) in enumerate(
      zip(
          results["documents"][0],
          results["metadatas"][0],
          results["distances"][0],
      ),
      start=1,
  ):
    cosine_sim = 1.0 - dist
    preview = doc[:220].replace("\n", " ")
    print(
        f"\n[{rank}] Similarity: {cosine_sim:.4f} | "
        f"Source: {meta['source_file']} (Page {meta['page_number']})"
    )
    print(f"    Preview: {preview}...")


if __name__ == "__main__":
  col, embed_model = build_vector_index()

  # Replace this sample question with a real question from your uploaded PDFs
  sample_query = "What are the eligibility rules and key limits?"
  test_retrieval(col, embed_model, query=sample_query, top_k=3)