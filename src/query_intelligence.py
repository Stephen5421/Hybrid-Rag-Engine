import json
import re
import time

from corpus_config import DOMAIN_INFO
from llm_router import LLMRouter

VALID_DOMAINS = ("history_1926", "zoology", "astronomy")
VALID_STRATEGIES = (
    "hybrid_rag",
    "sql_aggregate",
    "sql_then_rag",
    "catalog_refusal",
)

SQL_SCHEMA_DESC = """SQLite Database Schema (storage/facts.db):
1. Table `species_facts` (1,453 DK Animal Encyclopedia species factboxes):
   - common_name (TEXT), scientific_name (TEXT)
   - status (TEXT: 'Least concern', 'Vulnerable', 'Near threatened', 'Endangered', 'Critically endangered', 'Data deficient', 'Not evaluated', 'Extinct in the wild')
   - social_unit (TEXT: e.g. 'Group', 'Individual', 'Pair', 'Colonial')
   - location (TEXT: e.g. 'Africa, S. Asia', 'Australia')
   - weight_raw (TEXT), weight_kg_min (REAL), weight_kg_max (REAL)
   - length_raw (TEXT), length_cm_max (REAL)
   - source_file (TEXT), page_number (INTEGER), parent_id (TEXT), summary_snippet (TEXT — prose only)
2. Table `astronomy_glossary` (3,253 Astronomy Encyclopedia sections):
   - headword (TEXT), cross_refs (TEXT), source_file (TEXT), page_number (INTEGER), parent_id (TEXT), summary_snippet (TEXT)"""

ROUTER_SYSTEM_PROMPT = f"""You are a Data-Aware RAG Query Router & Execution Planner for a 3-encyclopedia knowledge base:
- "history_1926": 1926 Encyclopaedia Britannica (1910–1926 world history, WWI, treaties, politics, early 20th-century science/aviation). Hard cutoff: 1926.
- "zoology": 2017 DK Animal Encyclopedia (animals, species factboxes, habitats, conservation statuses).
- "astronomy": Philip's Astronomy Encyclopedia (stars, planets, galaxies, telescopes, astrophysics, A-Z glossary).

{SQL_SCHEMA_DESC}

Return ONLY valid JSON (no markdown fences) with this exact schema:
{{
  "standalone_query": "User question resolved with any needed context/pronouns from Conversation History",
  "strategy": "hybrid_rag" | "sql_aggregate" | "sql_then_rag" | "catalog_refusal",
  "sql_query": "Read-only SQLite SELECT query if strategy is sql_aggregate or sql_then_rag, else null",
  "era_filter": "1926" | "2017" | "modern" | null,
  "target_domains": ["zoology" | "astronomy" | "history_1926" ...],
  "reasoning": "1-sentence rationale for domain, strategy, and era choice",
  "rewritten_query": "search-optimized query with concrete domain nouns/synonyms",
  "sub_queries": [
    {{"query": "focused sub-query text", "domain": "history_1926" | "zoology" | "astronomy" | "all"}}
  ]
}}

Strategy Rules:
- "sql_aggregate": Use ONLY for counting, ranking, top-N, min/max, or multi-row attribute queries (e.g., "5 heaviest animals", "how many species are Critically endangered", "animals over 1000 kg"). Include common_name, scientific_name, status, weight_kg_max, location, source_file, page_number, parent_id where helpful, and LIMIT <= 20.
- "sql_then_rag": Use when filtering by structured species attributes AND needing rich prose details (e.g., "Which cats are Endangered or Vulnerable and where do they live?"). Your SELECT MUST include `parent_id`, `source_file`, `page_number`! For cats/felids, match `lower(scientific_name) LIKE '%panthera%' OR lower(common_name) LIKE '%cat%' OR lower(common_name) IN ('lion','tiger','cheetah','leopard','jaguar','snow leopard','ocelot','lynx','puma','serval','caracal') OR lower(summary_snippet) LIKE '%felid%'`.
- "catalog_refusal": Use ONLY when the question is unmistakably outside ALL 3 encyclopedias (e.g. World War II 1939–1945, penicillin 1928, modern politics/software), OR when the user locked a domain that excludes the topic (e.g. asking about African Lions while locked to history_1926).
- "hybrid_rag": Default for conceptual, historical, single-species, definition, and comparative questions.
- NEVER include book/source titles ("Encyclopaedia Britannica", "1926", "Animal Encyclopedia", "Astronomy Encyclopedia", "Philip's") inside rewritten_query or sub_queries."""

HYDE_SYSTEM_PROMPT = """You write short hypothetical encyclopedia reference passages for dense semantic search (HyDE).
Given a standalone user question, write a concise 2-3 sentence factual encyclopedia-style excerpt that would likely answer the question, using authentic domain terminology. Do NOT mention that it is hypothetical."""

CRAG_SYSTEM_PROMPT = """You are a Corrective RAG (CRAG) Retrieval Evaluator & Query Corrector.
Given a user question and the top retrieved excerpts (with their rerank scores), decide whether the excerpts are sufficient to answer the question, or if retrieval missed the real target.

Return ONLY valid JSON (no markdown fences):
{
  "verdict": "CORRECT" | "AMBIGUOUS" | "INCORRECT",
  "reason": "1-sentence explanation",
  "corrective_query": "better search query using alternative keywords, scientific names, or broader terminology",
  "broaden_domain": true | false
}

Rules:
- Choose "CORRECT" if at least one excerpt directly contains relevant facts for the question.
- Choose "INCORRECT" or "AMBIGUOUS" if the retrieved chunks are about the wrong species/topic/era or only tangential mentions, AND propose a sharper corrective_query (for example, adding scientific names, synonyms, or removing distracting words).
- Set broaden_domain=true if the initial domain filter likely excluded the right encyclopedia."""


def _parse_json_response(raw_text: str) -> dict | None:
  """Extract JSON object from LLM output, handling optional code fences."""
  cleaned = raw_text.strip()
  fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
  if fenced:
    cleaned = fenced.group(1)
  else:
    brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if brace_match:
      cleaned = brace_match.group(0)
  try:
    data = json.loads(cleaned)
    return data if isinstance(data, dict) else None
  except json.JSONDecodeError:
    return None


def _clean_domains(raw_domains) -> list[str]:
  if not isinstance(raw_domains, list):
    return []
  return [d for d in raw_domains if d in VALID_DOMAINS]


def _format_history_snippet(
    chat_history: list[dict] | None, max_turns: int = 4
) -> str:
  """Format the most recent chat turns concisely for pronoun/topic resolution."""
  if not chat_history:
    return ""
  recent = chat_history[-(max_turns * 2) :]
  lines: list[str] = []
  for msg in recent:
    role = msg.get("role", "user").upper()
    content = re.sub(r"\s+", " ", str(msg.get("content", ""))).strip()
    if not content:
      continue
    if len(content) > 320:
      content = content[:320] + "..."
    lines.append(f"{role}: {content}")
  return "\n".join(lines)


def build_query_plan(
    llm_router: LLMRouter,
    query: str,
    transform_mode: str = "none",
    auto_route: bool = False,
    manual_domain: str | None = None,
    chat_history: list[dict] | None = None,
    use_history: bool = True,
    enable_data_aware: bool = True,
    catalog_summary: list[dict] | None = None,
) -> dict:
  """Condense follow-ups, choose Data-Aware execution strategy, route domains, and transform query."""
  t0 = time.perf_counter()
  fixed_domain = (
      None if manual_domain in (None, "", "all", "auto") else manual_domain
  )
  history_text = _format_history_snippet(chat_history) if use_history else ""
  has_history = bool(history_text)

  # Fast path: zero extra LLM calls when routing, history, transform, and data-aware are off
  if (
      not has_history
      and not auto_route
      and transform_mode == "none"
      and not enable_data_aware
  ):
    return {
        "raw_query": query,
        "standalone_query": query,
        "history_used": False,
        "strategy": "hybrid_rag",
        "sql_query": None,
        "era_filter": None,
        "mode": "none",
        "auto_route": False,
        "target_domains": [fixed_domain] if fixed_domain else ["all"],
        "search_queries": [
            {"query": query, "vector_query": query, "domain": fixed_domain}
        ],
        "hypothetical_doc": None,
        "reasoning": "Direct raw query (no routing, history, or transformation).",
        "plan_ms": 0.0,
        "plan_model": None,
    }

  plan_model = None
  standalone_query = query
  strategy = "hybrid_rag"
  sql_query = None
  era_filter = None
  routed_domains: list[str] = [fixed_domain] if fixed_domain else []
  rewritten_query = query
  sub_queries: list[dict] = []
  reasoning = "Manual domain scope."
  hypothetical_doc = None

  if (
      has_history
      or auto_route
      or enable_data_aware
      or transform_mode in ("rewrite", "multi_query")
  ):
    scope_hint = (
        f"User locked domain='{fixed_domain}'."
        if fixed_domain
        else (
            "Determine target_domains automatically."
            if auto_route
            else "User selected domain='all'."
        )
    )
    catalog_block = ""
    if catalog_summary:
      cat_lines = [
          f"- {r['domain']} (era={r['era']}, valid_until={r['valid_until']},"
          f" type={r['doc_type']}): {r['notes']}"
          for r in catalog_summary
      ]
      catalog_block = "Corpus Catalog:\n" + "\n".join(cat_lines) + "\n\n"

    history_block = (
        f"Conversation History:\n{history_text}\n\n" if has_history else ""
    )
    da_note = (
        "Data-Aware SQL/Catalog routing is ENABLED."
        if enable_data_aware
        else "Data-Aware SQL/Catalog routing is DISABLED; always set strategy='hybrid_rag' and sql_query=null."
    )
    user_msg = (
        f"Mode: {transform_mode}\n{scope_hint}\n{da_note}\n\n"
        f"{catalog_block}{history_block}User Question: {query}"
    )
    try:
      raw_json, plan_model = llm_router.generate(
          user_msg, ROUTER_SYSTEM_PROMPT
      )
      parsed = _parse_json_response(raw_json)
    except Exception as err:
      parsed = None
      reasoning = f"Planner fallback ({err})"

    if parsed:
      standalone_query = str(
          parsed.get("standalone_query") or query
      ).strip()
      if enable_data_aware:
        raw_strat = str(parsed.get("strategy") or "hybrid_rag").strip()
        if raw_strat in VALID_STRATEGIES:
          strategy = raw_strat
        raw_sql = parsed.get("sql_query")
        if isinstance(raw_sql, str) and raw_sql.strip():
          sql_query = raw_sql.strip()
        era_val = parsed.get("era_filter")
        if era_val in ("1926", "2017", "modern"):
          era_filter = era_val

      # If user explicitly locked a domain without SQL capability (history_1926), don't run SQL on zoology/astronomy
      if fixed_domain == "history_1926" and strategy in (
          "sql_aggregate",
          "sql_then_rag",
      ):
        strategy = "catalog_refusal"
        sql_query = None

      if auto_route and not fixed_domain:
        routed_domains = _clean_domains(parsed.get("target_domains"))
      reasoning = str(parsed.get("reasoning") or reasoning).strip()
      rewritten_query = str(
          parsed.get("rewritten_query") or standalone_query
      ).strip()

      raw_subs = parsed.get("sub_queries")
      if isinstance(raw_subs, list):
        for item in raw_subs[:3]:
          if isinstance(item, dict) and item.get("query"):
            sq_dom = item.get("domain")
            if fixed_domain:
              sq_dom = fixed_domain
            elif not auto_route:
              sq_dom = None
            elif sq_dom not in VALID_DOMAINS:
              sq_dom = routed_domains[0] if len(routed_domains) == 1 else None
            sub_queries.append({
                "query": str(item["query"]).strip(),
                "vector_query": str(item["query"]).strip(),
                "domain": sq_dom,
            })

  if transform_mode == "hyde" and strategy == "hybrid_rag":
    domain_hint = (
        DOMAIN_INFO[fixed_domain]["label"]
        if fixed_domain in DOMAIN_INFO
        else (
            ", ".join(DOMAIN_INFO[d]["label"] for d in routed_domains)
            if routed_domains
            else "Reference Encyclopedia"
        )
    )
    try:
      hypothetical_doc, hyde_model = llm_router.generate(
          f"Source style: {domain_hint}\nQuestion: {standalone_query}",
          HYDE_SYSTEM_PROMPT,
      )
      hypothetical_doc = hypothetical_doc.strip()
      plan_model = plan_model or hyde_model
    except Exception:
      hypothetical_doc = None

  effective_domains = routed_domains or ([fixed_domain] if fixed_domain else [])
  if transform_mode == "multi_query" and sub_queries:
    final_queries = sub_queries
  elif transform_mode == "hyde":
    vec_q = hypothetical_doc or rewritten_query
    if len(effective_domains) > 1:
      final_queries = [
          {"query": rewritten_query, "vector_query": vec_q, "domain": dom}
          for dom in effective_domains
      ]
    else:
      dom = effective_domains[0] if len(effective_domains) == 1 else None
      final_queries = [
          {"query": rewritten_query, "vector_query": vec_q, "domain": dom}
      ]
  else:
    q_text = rewritten_query if transform_mode == "rewrite" else standalone_query
    if len(effective_domains) > 1:
      final_queries = [
          {"query": q_text, "vector_query": q_text, "domain": dom}
          for dom in effective_domains
      ]
    else:
      dom = effective_domains[0] if len(effective_domains) == 1 else None
      final_queries = [
          {"query": q_text, "vector_query": q_text, "domain": dom}
      ]

  return {
      "raw_query": query,
      "standalone_query": standalone_query,
      "history_used": has_history and (standalone_query != query),
      "strategy": strategy,
      "sql_query": sql_query,
      "era_filter": era_filter,
      "mode": transform_mode,
      "auto_route": auto_route,
      "target_domains": effective_domains or ["all"],
      "search_queries": final_queries,
      "hypothetical_doc": hypothetical_doc,
      "reasoning": reasoning,
      "plan_ms": round((time.perf_counter() - t0) * 1000.0, 1),
      "plan_model": plan_model,
  }


def evaluate_and_correct_retrieval(
    llm_router: LLMRouter,
    standalone_query: str,
    chunks: list[dict],
    current_domains: list[str],
) -> dict:
  """CRAG grader: diagnose weak/borderline retrieval and propose a corrective query."""
  excerpts_preview = []
  for idx, c in enumerate(chunks[:3], start=1):
    sec = f" [{c['section_title']}]" if c.get("section_title") else ""
    snippet = re.sub(r"\s+", " ", c["text"])[:260]
    excerpts_preview.append(
        f"[{idx}] score={c['rerank_score']:.4f} | domain={c.get('domain')}"
        f" | {c['source_file']} p.{c['page_number']}{sec}: {snippet}"
    )

  user_msg = (
      f"Question: {standalone_query}\n"
      f"Current domain scope: {current_domains}\n\n"
      "Top Retrieved Excerpts:\n"
      + ("\n".join(excerpts_preview) if excerpts_preview else "(No chunks)")
  )
  try:
    raw, model_used = llm_router.generate(user_msg, CRAG_SYSTEM_PROMPT)
    parsed = _parse_json_response(raw) or {}
  except Exception as err:
    parsed = {"verdict": "INCORRECT", "reason": f"CRAG fallback ({err})"}
    model_used = None

  verdict = str(parsed.get("verdict", "INCORRECT")).upper()
  if verdict not in {"CORRECT", "AMBIGUOUS", "INCORRECT"}:
    verdict = "AMBIGUOUS"

  return {
      "verdict": verdict,
      "reason": str(parsed.get("reason", "Low retrieval confidence.")).strip(),
      "corrective_query": str(
          parsed.get("corrective_query") or standalone_query
      ).strip(),
      "broaden_domain": bool(parsed.get("broaden_domain", False)),
      "crag_model": model_used,
  }
