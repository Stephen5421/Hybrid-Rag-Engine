from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
PDF_DIR = PROJECT_ROOT / "data" / "raw_pdfs"
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed_chunks.json"
MANIFEST_PATH = PROJECT_ROOT / "data" / "ingest_manifest.json"
CHROMA_DIR = PROJECT_ROOT / "storage" / "chroma_db"
SPARSE_BM25_CACHE = PROJECT_ROOT / "storage" / "sparse_bm25_csc.pkl"
RERANK_CACHE_DIR = PROJECT_ROOT / "storage" / "flashrank_cache"
REPORT_PATH = PROJECT_ROOT / "storage" / "eval_results.json"

STAGE2_PARENTS_PATH = PROJECT_ROOT / "data" / "stage2_parents.json"
STAGE2_CHILDREN_PATH = PROJECT_ROOT / "data" / "stage2_children.json"
STAGE2_COLLECTION_NAME = "encyclopedia_stage2_children"
STAGE2_BM25_CACHE = PROJECT_ROOT / "storage" / "stage2_bm25_csc.pkl"
FACTS_DB_PATH = PROJECT_ROOT / "storage" / "facts.db"

COLLECTION_NAME = "britannica_1926"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
FAST_RERANK_MODEL = "ms-marco-TinyBERT-L-2-v2"
ACCURATE_RERANK_MODEL = "ms-marco-MiniLM-L-12-v2"
RERANKER_MODELS = [FAST_RERANK_MODEL, ACCURATE_RERANK_MODEL]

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

DOMAIN_INFO = {
    "history_1926": {
        "label": "1926 Britannica (1910–1926 History)",
        "era": "1926",
        "valid_until": 1926,
        "doc_type": "historical_narrative",
        "dense_weight": 0.50,
        "sparse_weight": 0.50,
        "rule": (
            "Preserve the historical 1926 perspective and terminology of these"
            " volumes, and do not introduce post-1926 facts."
        ),
    },
    "zoology": {
        "label": "Animal Encyclopedia (2017)",
        "era": "2017",
        "valid_until": 2017,
        "doc_type": "structured_factbox_and_prose",
        "dense_weight": 0.55,
        "sparse_weight": 0.45,
        "rule": (
            "Report species traits, habitats, diets, and classifications"
            " accurately from the provided excerpts."
        ),
    },
    "astronomy": {
        "label": "Astronomy Encyclopedia",
        "era": "modern",
        "valid_until": None,
        "doc_type": "alphabetical_glossary_and_crossref",
        "dense_weight": 0.45,
        "sparse_weight": 0.55,
        "rule": (
            "Preserve astronomical terms, measurements, and classifications"
            " accurately from the provided excerpts."
        ),
    },
    "general": {
        "label": "General Reference",
        "era": "unknown",
        "valid_until": None,
        "doc_type": "general",
        "dense_weight": 0.50,
        "sparse_weight": 0.50,
        "rule": "",
    },
}


def infer_domain_metadata(filename: str) -> dict[str, str]:
  """Infer domain and publication era from a PDF filename."""
  lowered = filename.lower()
  if "animal" in lowered or "zoology" in lowered:
    domain = "zoology"
  elif "astro" in lowered:
    domain = "astronomy"
  elif "encyclopedia" in lowered or "britannica" in lowered:
    domain = "history_1926"
  else:
    domain = "general"

  info = DOMAIN_INFO[domain]
  return {
      "domain": domain,
      "domain_label": info["label"],
      "era": info["era"],
  }


def build_system_prompt(domain_filter: str | None = None) -> str:
  """Build a strictly grounded system prompt tailored to the active corpus scope."""
  if domain_filter and domain_filter in DOMAIN_INFO:
    scope_desc = DOMAIN_INFO[domain_filter]["label"]
    extra_rule = DOMAIN_INFO[domain_filter]["rule"]
  else:
    scope_desc = (
        "a multi-encyclopedia knowledge base (1926 Encyclopaedia Britannica,"
        " Animal Encyclopedia, and Astronomy Encyclopedia)"
    )
    extra_rule = (
        "Excerpts may come from either historical 1926 volumes or modern"
        " science encyclopedias; preserve each source's own context and"
        " terminology without blending unsupported facts."
    )

  rule_4 = f"\n4. {extra_rule}" if extra_rule else ""
  return (
      f"You are a strict data-aware research assistant answering questions"
      f" using ONLY the provided excerpts and structured query results from"
      f" {scope_desc}.\n\n"
      "Rules you must never break:\n"
      "1. Rely EXCLUSIVELY on the provided context excerpts / SQL rows. Do NOT"
      " use outside knowledge or extrapolate beyond the text.\n"
      "2. Cite the exact source file and page number inline after every"
      " factual claim using the format: [source_file, Page X].\n"
      "3. Respect each excerpt's [Era: ...] tag: do not blend historical 1926"
      " claims with 2017/modern facts as if from the same year; explicitly"
      " attribute eras when comparing.\n"
      "4. If the provided evidence does not contain enough information to"
      ' answer the question, state clearly: "The provided excerpts do not'
      ' contain information to answer this question." Do not guess.'
      f"{rule_4}".replace("\n4. ", "\n5. ", 1)
  )
