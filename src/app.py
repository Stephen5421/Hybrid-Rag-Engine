from pathlib import Path
import sys
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
  sys.path.insert(0, str(SRC_DIR))

from corpus_config import (
    ACCURATE_RERANK_MODEL,
    DOMAIN_INFO,
    FAST_RERANK_MODEL,
    RERANKER_MODELS,
)
from fast_hybrid_rag import FastHybridRAG

st.set_page_config(
    page_title="Multi-Encyclopedia Hybrid RAG",
    page_icon="📚",
    layout="wide",
)

TRANSFORM_LABELS = {
    "none": "None (Raw Query)",
    "rewrite": "Query Rewrite / Synonym Expansion",
    "hyde": "HyDE (Hypothetical Document Embedding)",
    "multi_query": "Multi-Query Decomposition",
}


@st.cache_resource(
    show_spinner="Loading INT8 Embeddings, CSC-BM25 & Rerankers..."
)
def load_rag_engine() -> FastHybridRAG:
  return FastHybridRAG()


def _format_scope_label(domain_key: str) -> str:
  if domain_key == "auto":
    return "Auto-Route"
  if domain_key == "all":
    return "All"
  return DOMAIN_INFO.get(domain_key, {}).get("label", domain_key)


def _render_assistant_meta(meta: dict) -> None:
  """Render retrieval telemetry, Stage 3 query plan trace, and source excerpts."""
  domain_key = meta.get("domain", "all")
  scope_label = _format_scope_label(domain_key)
  mode_label = meta.get("mode", "Stage 2 Parent-Child")
  timings = meta["timings"]
  plan = meta.get("plan") or {}
  crag = meta.get("crag") or {}
  sql_info = meta.get("sql") or {}
  strategy = plan.get("strategy", "hybrid_rag")

  routed = plan.get("target_domains") or []
  routed_str = ", ".join(routed) if routed else scope_label

  if meta["gated"]:
    if crag.get("verdict") == "CATALOG_REFUSAL":
      st.warning(
          f"Data-Aware Catalog Refusal in {timings['total_ms']} ms "
          f"(Scope: {scope_label} | {plan.get('reasoning', 'Outside corpus coverage.')} "
          "— 0 retrieval/generation tokens used)."
      )
    else:
      crag_note = (
          f" | CRAG retried: {crag['verdict']}"
          if crag.get("triggered")
          else ""
      )
      st.warning(
          f"Fast-Fail Confidence Gate triggered in {timings['total_ms']} ms "
          f"({mode_label} | Scope: {scope_label} -> {routed_str}{crag_note} | "
          f"Top score {meta['top_score']:.4f} < {meta['threshold']:.2f} — 0 generation tokens used)."
      )
  else:
    plan_part = (
        f"Plan: {timings.get('plan_ms', 0.0)} ms | "
        if timings.get("plan_ms", 0.0) > 0
        else ""
    )
    sql_part = (
        f"SQL: {timings.get('sql_ms', 0.0)} ms | "
        if timings.get("sql_ms", 0.0) > 0
        else ""
    )
    crag_part = (
        f" | CRAG: {timings.get('crag_ms', 0.0)} ms"
        if timings.get("crag_ms", 0.0) > 0
        else ""
    )
    xref_part = (
        f" | Cross-Ref: {timings.get('cross_ref_ms', 0.0)} ms"
        if timings.get("cross_ref_ms", 0.0) > 0
        else ""
    )
    st.caption(
        f"Strategy: `{strategy}` · {mode_label} · Routed: `{routed_str}` · "
        f"Total: {timings['total_ms']} ms ({plan_part}{sql_part}"
        f"Vec: {timings['dense_ms']} ms | BM25: {timings['bm25_ms']} ms | "
        f"Rerank: {timings['rerank_ms']} ms{crag_part}{xref_part}) · "
        f"LLM: {meta['model']}"
    )

  if plan and (
      plan.get("history_used")
      or plan.get("auto_route")
      or plan.get("mode", "none") != "none"
      or strategy != "hybrid_rag"
      or sql_info
      or crag.get("triggered")
      or crag.get("verdict") not in (None, "SKIPPED")
      or meta.get("cross_refs")
  ):
    with st.expander(
        "Data-Aware Strategy, Query Intelligence & CRAG Trace", expanded=False
    ):
      if plan.get("history_used"):
        st.markdown(
            f"**Standalone Query (from Chat Memory):** `{plan.get('standalone_query')}`"
        )
      st.markdown(
          f"**Execution Strategy:** `{strategy}` | "
          f"**Transform Mode:** `{plan.get('mode', 'none')}` | "
          f"**Routed Domains:** `{routed}` | "
          f"**Era Filter:** `{plan.get('era_filter') or 'All'}`"
      )
      if plan.get("reasoning"):
        st.markdown(f"**Planner Rationale:** {plan['reasoning']}")
      if sql_info:
        st.markdown("**Generated Read-Only SQL (`storage/facts.db`):**")
        st.code(sql_info.get("sql_query", ""), language="sql")
        if sql_info.get("error"):
          st.error(f"SQL fallback triggered: {sql_info['error']}")
        elif sql_info.get("rows"):
          st.dataframe(sql_info["rows"], use_container_width=True)
      for idx, sq in enumerate(plan.get("search_queries", []), start=1):
        st.markdown(
            f"- Sub-Query {idx} (`domain={sq.get('domain') or 'all'}`): "
            f"`{sq['query']}`"
        )
      if plan.get("hypothetical_doc"):
        st.markdown("**HyDE Hypothetical Passage (for Dense Embedding):**")
        st.info(plan["hypothetical_doc"])
      if crag and crag.get("verdict") not in (None, "SKIPPED", "SQL_DIRECT"):
        st.markdown(
            f"**CRAG Verdict:** `{crag.get('verdict')}` | "
            f"**Retried:** `{crag.get('triggered')}` | "
            f"**Score:** `{crag.get('initial_top_score', 0.0):.4f}` -> "
            f"`{crag.get('final_top_score', 0.0):.4f}`"
        )
        if crag.get("reason"):
          st.markdown(f"**CRAG Reason:** {crag['reason']}")
        if crag.get("corrective_query"):
          st.markdown(
              f"**CRAG Corrective Query:** `{crag['corrective_query']}` "
              f"(Broadened Domain: `{crag.get('broadened')}`)"
          )
      if meta.get("cross_refs"):
        st.markdown(
            "**1-Hop Cross-Reference(s) Followed:** "
            + ", ".join(f"`{t}`" for t in meta["cross_refs"])
        )

  chunks = meta.get("chunks") or []
  if chunks:
    with st.expander(f"Inspect Retrieved Sources ({len(chunks)} Excerpts)"):
      for idx, chunk in enumerate(chunks, start=1):
        sec_badge = (
            f" · Section: `{chunk['section_title']}`"
            if chunk.get("section_title")
            else ""
        )
        lvl_badge = (
            f" · `{chunk['retrieval_level']}`"
            if chunk.get("retrieval_level")
            else ""
        )
        st.markdown(
            f"**[{idx}] {chunk['source_file']} — Page {chunk['page_number']}** "
            f"| Domain: `{chunk.get('domain', 'general')}`{sec_badge}{lvl_badge} "
            f"| Rerank Score: `{chunk['rerank_score']:.4f}` | Origin: `{chunk['origin']}`"
        )
        if chunk.get("matched_child"):
          st.caption(
              "Matched Child (Small-to-Big): "
              + chunk["matched_child"][:240].replace("\n", " ")
              + "..."
          )
        st.text(chunk["text"])
        if idx < len(chunks):
          st.divider()


rag = load_rag_engine()
domain_counts = rag.get_domain_counts()

# --- Sidebar Controls ---
with st.sidebar:
  st.header("Stage 2: Chunking")
  chunk_modes = ["Stage 1: Flat Chunks (1500 chars)"]
  if rag.stage2_ready:
    chunk_modes.append("Stage 2: Structure-Aware Parent-Child (Small-to-Big)")
  selected_mode = st.radio(
      "Chunking Strategy",
      options=chunk_modes,
      index=1 if rag.stage2_ready else 0,
  )
  use_parent_child = selected_mode.startswith("Stage 2")

  st.divider()
  st.header("Stage 1 & 3: Domain Routing")
  scope_options = ["auto", "all"] + [
      dom for dom in DOMAIN_INFO if dom in domain_counts
  ]
  selected_domain = st.selectbox(
      "Knowledge Base Scope",
      options=scope_options,
      format_func=lambda key: (
          "Auto-Route (LLM Picks Encyclopedia)"
          if key == "auto"
          else (
              f"All Encyclopedias ({sum(domain_counts.values()):,} chunks)"
              if key == "all"
              else f"{DOMAIN_INFO[key]['label']} ({domain_counts.get(key, 0):,})"
          )
      ),
  )
  auto_route = selected_domain == "auto"

  st.divider()
  st.header("Stage 3: Query Intelligence")
  transform_mode = st.selectbox(
      "Query Transformation",
      options=list(TRANSFORM_LABELS.keys()),
      index=1,
      format_func=lambda k: TRANSFORM_LABELS[k],
      help=(
          "None: raw query. Rewrite: synonym/domain expansion. HyDE: embed a"
          " hypothetical answer. Multi-Query: decompose comparative questions."
      ),
  )
  reranker_model = st.selectbox(
      "Cross-Encoder Reranker",
      options=RERANKER_MODELS,
      index=1,
      format_func=lambda m: (
          f"{m} (Fast)" if m == FAST_RERANK_MODEL else f"{m} (Accurate)"
      ),
  )
  enable_cross_ref = st.checkbox(
      "1-Hop Cross-Ref Expansion (Astronomy)", value=True
  )
  exclude_index_pages = st.checkbox(
      "Filter Back-of-Book Index Pages (p.612+)", value=True
  )

  st.divider()
  st.header("Stage 4 & Data-Aware RAG")
  enable_data_aware = st.checkbox(
      "Data-Aware Routing (SQLite + Catalog + Weighted RRF)",
      value=bool(rag.catalog_summary),
      help=(
          "Route analytical/filtering questions to storage/facts.db (1,453"
          " species factboxes), refuse out-of-era traps via Corpus Catalog,"
          " and apply weighted RRF + era tags."
      ),
  )
  use_history = st.checkbox(
      "Conversational Memory (Rewrite Follow-ups)",
      value=True,
      help="Resolve pronouns ('it', 'they', 'the males') using prior chat turns.",
  )
  enable_crag = st.checkbox(
      "Corrective RAG (CRAG Self-Correction)",
      value=True,
      help="Grade weak/borderline retrieval and retry once with a corrective query.",
  )
  if rag.catalog_summary:
    with st.expander("Corpus Catalog (facts.db)", expanded=False):
      for row in rag.catalog_summary:
        st.markdown(
            f"**{row['label']}** (`era={row['era']}`)\n"
            f"- Chunks: `{row['stage1_chunks']:,}` | Parents: `{row['stage2_parents']:,}`"
        )

  st.divider()
  st.header("Retrieval Controls")
  final_k = st.slider("Top-K Excerpts", min_value=2, max_value=6, value=4)
  min_rerank_score = st.slider(
      "Confidence Gate Threshold",
      min_value=0.00,
      max_value=0.50,
      value=0.15,
      step=0.05,
  )

  st.divider()
  st.subheader("Try Sample Questions")
  sample_questions = [
      "Which cats in the Animal Encyclopedia are Endangered or Vulnerable and where do they live?",
      "What are the 5 heaviest animals in the Animal Encyclopedia?",
      "Tell me about a Lion and its natural habitat in Africa.",
      "Compare how 1926 Britannica and Astronomy Encyclopedia explain relativity.",
      "What is a Dobsonian telescope and what is field rotation?",
      "What is atomic mass unit (amu)?",
      "What was the Locarno Pact and which countries signed it?",
      "How did Alexander Fleming discover penicillin in 1928? (Trap)",
  ]

  selected_sample = None
  for sample in sample_questions:
    if st.button(sample, use_container_width=True):
      selected_sample = sample.replace(" (Trap)", "")

  st.divider()
  if st.button("Clear Conversation", use_container_width=True):
    st.session_state.messages = []
    st.rerun()


# --- Main Header ---
st.title("Multi-Encyclopedia Hybrid RAG Assistant")
st.caption(
    "Stage 4 Memory & CRAG -> Stage 3 Query Intelligence -> "
    "Stage 2 Parent-Child Hybrid Search -> MiniLM/TinyBERT Reranking"
)

if "messages" not in st.session_state:
  st.session_state.messages = []

for msg in st.session_state.messages:
  with st.chat_message(msg["role"]):
    st.markdown(msg["content"])
    if msg["role"] == "assistant" and "meta" in msg:
      _render_assistant_meta(msg["meta"])

prompt = st.chat_input(
    "Ask across 1926 Britannica, Animal Encyclopedia, and Astronomy Encyclopedia..."
)
if selected_sample:
  prompt = selected_sample

if prompt:
  prior_history = list(st.session_state.messages)
  st.session_state.messages.append({"role": "user", "content": prompt})
  with st.chat_message("user"):
    st.markdown(prompt)

  with st.chat_message("assistant"):
    chunks, telemetry = rag.retrieve_intelligent(
        prompt,
        candidate_k=15,
        final_k=final_k,
        domain=None if selected_domain in ("auto", "all") else selected_domain,
        auto_route=auto_route,
        transform_mode=transform_mode,
        use_parent_child=use_parent_child,
        reranker_model=reranker_model,
        enable_cross_ref=enable_cross_ref,
        exclude_index_pages=exclude_index_pages,
        chat_history=prior_history,
        use_history=use_history,
        enable_crag=enable_crag,
        min_rerank_score=min_rerank_score,
        enable_data_aware=enable_data_aware,
    )
    top_score = max((c["rerank_score"] for c in chunks), default=0.0)
    plan = telemetry["plan"]
    crag = telemetry["crag"]
    sql_info = telemetry.get("sql")
    routed_domains = plan.get("target_domains") or []
    gen_domain = (
        routed_domains[0]
        if len(routed_domains) == 1 and routed_domains[0] != "all"
        else None
    )

    if (
        plan.get("strategy") == "catalog_refusal"
        or not chunks
        or top_score < min_rerank_score
    ):
      answer_text = (
          "The provided excerpts do not contain information to answer this"
          " question."
      )
      used_model = (
          "Catalog Refusal (Skipped Retrieval & LLM)"
          if plan.get("strategy") == "catalog_refusal"
          else "Confidence Gate (Skipped LLM)"
      )
      gated = True
    else:
      gated = False
      context_block = rag.build_context_block(chunks)
      effective_q = plan.get("standalone_query") or prompt
      user_prompt = (
          f"Context Excerpts:\n{context_block}\n\n"
          f"Question: {effective_q}\n\n"
          "Answer using only the context excerpts above and include inline"
          " citations:"
      )
      with st.spinner("Generating grounded answer with citations..."):
        answer_text, used_model = rag._generate_with_fallback(
            user_prompt, domain=gen_domain
        )

    st.markdown(answer_text)
    turn_meta = {
        "mode": (
            "Stage 2 Parent-Child" if use_parent_child else "Stage 1 Flat"
        ),
        "domain": selected_domain,
        "timings": telemetry["timings"],
        "plan": plan,
        "sql": sql_info,
        "crag": crag,
        "cross_refs": telemetry["cross_refs"],
        "reranker_model": telemetry["reranker_model"],
        "model": used_model,
        "chunks": chunks,
        "gated": gated,
        "top_score": top_score,
        "threshold": min_rerank_score,
    }
    _render_assistant_meta(turn_meta)

  st.session_state.messages.append({
      "role": "assistant",
      "content": answer_text,
      "meta": turn_meta,
  })
