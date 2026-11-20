from pathlib import Path
import sys
import streamlit as st

PROJECT_ROOT = Path(r"C:\Users\steph\Desktop\Interview Practice Projects\RAG")
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fast_hybrid_rag import FastHybridRAG

st.set_page_config(
    page_title="1926 Encyclopaedia Britannica — Hybrid RAG",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading INT8 Embeddings, CSC-BM25 & TinyBERT Reranker...")
def load_rag_engine() -> FastHybridRAG:
  return FastHybridRAG()


# --- Sidebar Controls & Sample Prompts ---
with st.sidebar:
  st.header("Retrieval Controls")
  final_k = st.slider(
      "Top-K Reranked Excerpts",
      min_value=2,
      max_value=6,
      value=4,
      help="Number of top reranked chunks sent to Gemini.",
  )
  min_rerank_score = st.slider(
      "Confidence Gate Threshold",
      min_value=0.00,
      max_value=0.50,
      value=0.15,
      step=0.05,
      help=(
          "If the best reranked excerpt scores below this threshold, skip the"
          " LLM call and refuse immediately."
      ),
  )

  st.divider()
  st.subheader("Try Sample Questions")
  sample_questions = [
      "What archaeological discoveries were made at Tell el 'Obeid?",
      "What was the Locarno Pact and which countries signed it?",
      "How did wireless telegraphy advance between 1910 and 1926?",
      "What role did Mustafa Kemal play in modern Turkey?",
      "Tell me about a Lion (Out-of-Scope Trap)",
  ]

  selected_sample = None
  for sample in sample_questions:
    if st.button(sample, use_container_width=True):
      selected_sample = sample.replace(" (Out-of-Scope Trap)", "")

  st.divider()
  if st.button("Clear Conversation", use_container_width=True):
    st.session_state.messages = []
    st.rerun()


# --- Main Header ---
st.title("1926 Encyclopaedia Britannica Research Assistant")
st.caption(
    "Hybrid Search (INT8 BGE-Small + SciPy CSC-BM25 + RRF) -> "
    "TinyBERT Cross-Encoder Reranking -> Grounded Gemini Generation"
)

rag = load_rag_engine()

if "messages" not in st.session_state:
  st.session_state.messages = []

# Render prior chat turns
for msg in st.session_state.messages:
  with st.chat_message(msg["role"]):
    st.markdown(msg["content"])
    if msg["role"] == "assistant" and "meta" in msg:
      meta = msg["meta"]
      if meta["gated"]:
        st.warning(
            f"Fast-Fail Confidence Gate triggered in {meta['timings']['total_ms']} ms "
            f"(Top score {meta['top_score']:.4f} was below {meta['threshold']:.2f} — 0 LLM tokens used)."
        )
      else:
        st.caption(
            f"Retrieved in {meta['timings']['total_ms']} ms "
            f"(Vector: {meta['timings']['dense_ms']} ms | "
            f"Sparse BM25: {meta['timings']['bm25_ms']} ms | "
            f"Rerank: {meta['timings']['rerank_ms']} ms) · Model: {meta['model']}"
        )

      if meta["chunks"]:
        with st.expander(
            f"Inspect Retrieved Sources ({len(meta['chunks'])} Excerpts)"
        ):
          for idx, chunk in enumerate(meta["chunks"], start=1):
            st.markdown(
                f"**[{idx}] {chunk['source_file']} — Page {chunk['page_number']}** "
                f"| Rerank Score: `{chunk['rerank_score']:.4f}` | Origin: `{chunk['origin']}`"
            )
            st.text(chunk["text"])
            if idx < len(meta["chunks"]):
              st.divider()

# Handle new input from either chat box or sidebar sample button
prompt = st.chat_input("Ask a question about 1910–1926 history, science, or politics...")
if selected_sample:
  prompt = selected_sample

if prompt:
  st.session_state.messages.append({"role": "user", "content": prompt})
  with st.chat_message("user"):
    st.markdown(prompt)

  with st.chat_message("assistant"):
    chunks, timings = rag.retrieve_and_rerank(
        prompt, candidate_k=15, final_k=final_k
    )
    top_score = chunks[0]["rerank_score"] if chunks else 0.0

    if not chunks or top_score < min_rerank_score:
      answer_text = (
          "The provided excerpts do not contain information to answer this"
          " question."
      )
      used_model = "Confidence Gate (Skipped LLM)"
      gated = True
      st.markdown(answer_text)
      st.warning(
          f"Fast-Fail Confidence Gate triggered in {timings['total_ms']} ms "
          f"(Top score {top_score:.4f} was below {min_rerank_score:.2f} — 0 LLM tokens used)."
      )
    else:
      gated = False
      context_block = rag.build_context_block(chunks)
      user_prompt = (
          f"Context Excerpts:\n{context_block}\n\n"
          f"Question: {prompt}\n\n"
          "Answer using only the context excerpts above and include inline"
          " citations:"
      )
      with st.spinner("Generating grounded answer with citations..."):
        answer_text, used_model = rag._generate_with_fallback(user_prompt)

      st.markdown(answer_text)
      st.caption(
          f"Retrieved in {timings['total_ms']} ms "
          f"(Vector: {timings['dense_ms']} ms | "
          f"Sparse BM25: {timings['bm25_ms']} ms | "
          f"Rerank: {timings['rerank_ms']} ms) · Model: {used_model}"
      )

    if chunks:
      with st.expander(f"Inspect Retrieved Sources ({len(chunks)} Excerpts)"):
        for idx, chunk in enumerate(chunks, start=1):
          st.markdown(
              f"**[{idx}] {chunk['source_file']} — Page {chunk['page_number']}** "
              f"| Rerank Score: `{chunk['rerank_score']:.4f}` | Origin: `{chunk['origin']}`"
          )
          st.text(chunk["text"])
          if idx < len(chunks):
            st.divider()

  st.session_state.messages.append({
      "role": "assistant",
      "content": answer_text,
      "meta": {
          "timings": timings,
          "model": used_model,
          "chunks": chunks,
          "gated": gated,
          "top_score": top_score,
          "threshold": min_rerank_score,
      },
  })