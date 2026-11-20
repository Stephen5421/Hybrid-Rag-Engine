import os
from pathlib import Path
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from openai import APIError as OpenAIAPIError
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# Anchored to your Windows project directory
PROJECT_ROOT = Path(r"C:\Users\steph\Desktop\Interview Practice Projects\RAG")
ENV_PATH = PROJECT_ROOT / ".env"
CHROMA_DIR = PROJECT_ROOT / "storage" / "chroma_db"

load_dotenv(dotenv_path=ENV_PATH)

COLLECTION_NAME = "britannica_1926"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"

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


class BaselineRAG:
  """Baseline semantic retriever routed through FreeLLMAPI (with direct fallbacks)."""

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

    if not CHROMA_DIR.exists():
      raise FileNotFoundError(
          f"ChromaDB directory not found at {CHROMA_DIR}. Run Step 2 first."
      )

    print("Loading embedding model and connecting to ChromaDB...")
    self.embed_model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
    self.chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    self.collection = self.chroma_client.get_collection(name=COLLECTION_NAME)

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

  def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
    """Embed query and return top_k cosine-similarity matches from ChromaDB."""
    query_vec = self.embed_model.encode(
        [query], normalize_embeddings=True
    ).tolist()

    results = self.collection.query(
        query_embeddings=query_vec,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_chunks: list[dict] = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
      retrieved_chunks.append({
          "text": doc,
          "source_file": meta["source_file"],
          "page_number": meta["page_number"],
          "similarity": round(1.0 - dist, 4),
      })
    return retrieved_chunks

  def build_context_block(self, chunks: list[dict]) -> str:
    """Format retrieved chunks with explicit source/page headers."""
    formatted_sections = []
    for idx, chunk in enumerate(chunks, start=1):
      header = (
          f"--- Excerpt {idx} | Source: {chunk['source_file']}, "
          f"Page {chunk['page_number']} ---"
      )
      formatted_sections.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(formatted_sections)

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

  def ask(self, query: str, top_k: int = 5) -> str:
    """Run end-to-end retrieval and grounded answer generation."""
    chunks = self.retrieve(query, top_k=top_k)

    print("\n" + "=" * 70)
    print(f"RETRIEVED TOP {len(chunks)} CHUNKS:")
    for i, c in enumerate(chunks, start=1):
      snippet = c["text"][:140].replace("\n", " ")
      print(
          f"  [{i}] Sim: {c['similarity']:.4f} | "
          f"{c['source_file']} (p. {c['page_number']}) -> {snippet}..."
      )
    print("=" * 70)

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
  rag = BaselineRAG()
  print("\nBaseline RAG (FreeLLMAPI Router) ready! Type 'exit' to quit.\n")

  while True:
    user_query = input("Ask Britannica (1926): ").strip()
    if not user_query:
      continue
    if user_query.lower() in {"exit", "quit"}:
      break

    answer = rag.ask(user_query, top_k=5)
    print(f"\nANSWER:\n{answer}\n")