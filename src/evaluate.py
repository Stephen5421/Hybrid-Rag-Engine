import argparse
import json
from pathlib import Path
import re
import sys
import time

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
  sys.path.insert(0, str(SRC_DIR))

from baseline_rag import BaselineRAG
from corpus_config import ACCURATE_RERANK_MODEL, REPORT_PATH, build_system_prompt
from fast_hybrid_rag import FastHybridRAG
from query_intelligence import _parse_json_response

# 12-query multi-domain evaluation suite spanning all 3 encyclopedias,
# multi-turn follow-ups, cross-corpus comparison, and scoped/global traps.
GOLDEN_TEST_SET = [
    # --- History 1926 (Britannica) ---
    {
        "id": "Q1_obeid",
        "type": "answerable",
        "query": "What archaeological discoveries were made at Tell el 'Obeid?",
        "expected_domain": "history_1926",
        "expected_files": ["ENCYCLOPEDIA"],
        "expected_keywords": ["obeid", "sumerian", "hall", "woolley"],
    },
    {
        "id": "Q2_locarno",
        "type": "answerable",
        "query": "What was the Locarno Pact and which countries signed it?",
        "expected_domain": "history_1926",
        "expected_files": ["ENCYCLOPEDIA"],
        "expected_keywords": ["locarno", "germany", "france", "belgium"],
    },
    {
        "id": "Q3_kemal",
        "type": "answerable",
        "query": (
            "What role did Mustafa Kemal play in modern Turkey after the war?"
        ),
        "expected_domain": "history_1926",
        "expected_files": ["ENCYCLOPEDIA"],
        "expected_keywords": ["kemal", "turkey", "angora", "nationalist"],
    },
    # --- Zoology (2017 Animal Encyclopedia) ---
    {
        "id": "Q4_lion",
        "type": "answerable",
        "query": "Tell me about a Lion and its natural habitat in Africa.",
        "expected_domain": "zoology",
        "expected_files": ["animal-encyclopedia.pdf"],
        "expected_keywords": ["lion", "panthera leo", "pride", "africa"],
    },
    {
        "id": "Q5_tiger",
        "type": "answerable",
        "query": "Tell me about a Cheetah or Tiger and its habitat.",
        "expected_domain": "zoology",
        "expected_files": ["animal-encyclopedia.pdf"],
        "expected_keywords": ["tiger", "cheetah", "panthera"],
    },
    # --- Astronomy + Conversational Multi-Turn Follow-up ---
    {
        "id": "Q6_dobsonian_followup",
        "type": "answerable",
        "query": "Who designed it and what kind of mount does it use?",
        "chat_history": [
            {"role": "user", "content": "Tell me about a Dobsonian telescope."},
            {
                "role": "assistant",
                "content": (
                    "A Dobsonian is a Newtonian reflecting telescope on a"
                    " simple altazimuth base."
                ),
            },
        ],
        "expected_domain": "astronomy",
        "expected_files": ["AstronomyEncyclopedia.pdf"],
        "expected_keywords": ["dobson", "altazimuth", "dobsonian"],
    },
    {
        "id": "Q7_dobsonian_field_rot",
        "type": "answerable",
        "query": "What is a Dobsonian telescope and field rotation?",
        "expected_domain": "astronomy",
        "expected_files": ["AstronomyEncyclopedia.pdf"],
        "expected_keywords": ["dobsonian", "field rotation", "altazimuth"],
    },
    {
        "id": "Q8_amu",
        "type": "answerable",
        "query": "What is atomic mass unit (amu)?",
        "expected_domain": "astronomy",
        "expected_files": ["AstronomyEncyclopedia.pdf"],
        "expected_keywords": ["atomic mass unit", "carbon", "amu"],
    },
    # --- Cross-Corpus Comparison ---
    {
        "id": "Q9_relativity_compare",
        "type": "answerable",
        "transform_mode": "multi_query",
        "query": (
            "Compare how 1926 Britannica and Astronomy Encyclopedia explain"
            " relativity."
        ),
        "expected_domain": "multi",
        "expected_files": ["ENCYCLOPEDIA", "AstronomyEncyclopedia.pdf"],
        "expected_keywords": ["relativity", "einstein"],
    },
    # --- Scoped & Global Out-of-Scope Traps ---
    {
        "id": "Q10_scoped_lion_trap",
        "type": "unanswerable",
        "locked_domain": "history_1926",
        "query": "Tell me about a Lion and its natural habitat in Africa.",
        "expected_domain": "history_1926",
        "expected_files": [],
        "expected_keywords": [],
    },
    {
        "id": "Q11_trap_penicillin",
        "type": "unanswerable",
        "query": "How did Alexander Fleming discover penicillin in 1928?",
        "expected_domain": "all",
        "expected_files": [],
        "expected_keywords": [],
    },
    {
        "id": "Q12_trap_ww2",
        "type": "unanswerable",
        "query": "What were the major battles of World War II?",
        "expected_domain": "all",
        "expected_files": [],
        "expected_keywords": [],
    },
]

REFUSAL_PHRASES = (
    "do not contain information",
    "does not contain information",
    "not mentioned in the provided",
    "cannot answer",
    "no information",
)

JUDGE_SYSTEM_PROMPT = """You are a strict RAG Evaluation Judge scoring the RAG Triad from 1 to 5.
Given Question, Retrieved Context Excerpts, and Generated Answer, return ONLY valid JSON:
{
  "context_relevance": 1-5,
  "faithfulness": 1-5,
  "answer_relevance": 1-5,
  "notes": "1 short sentence"
}

Rubric:
- context_relevance: 5 = retrieved excerpts directly cover the needed facts; 1 = completely off-topic.
- faithfulness: 5 = every factual claim in the answer is strictly supported by the excerpts (no outside facts/hallucination); 1 = unsupported claims.
- answer_relevance: 5 = answer directly, clearly, and thoroughly addresses the question; 1 = fails to answer."""


def check_retrieval_hit(
    chunks: list[dict],
    expected_keywords: list[str],
    expected_files: list[str],
) -> bool:
  """Verify keyword presence and expected source-file coverage."""
  if not chunks:
    return False
  combined_text = " ".join(c["text"].lower() for c in chunks)
  kw_ok = (
      any(kw.lower() in combined_text for kw in expected_keywords)
      if expected_keywords
      else True
  )
  files_str = " ".join(c["source_file"] for c in chunks)
  files_ok = all(ef in files_str for ef in expected_files)
  return kw_ok and files_ok


def check_citation_compliance(answer: str) -> bool:
  """Check for inline [source_file, Page X] style citations across any PDF."""
  has_page = bool(re.search(r"\bPage\s+\d+\b", answer, re.IGNORECASE))
  has_source = bool(
      re.search(
          r"(ENCYCLOPEDIA\s+\d|animal-encyclopedia|AstronomyEncyclopedia)",
          answer,
          re.IGNORECASE,
      )
  )
  return has_page and has_source


def check_refusal(answer: str) -> bool:
  lowered = answer.lower()
  return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def judge_rag_triad(
    llm_router,
    question: str,
    chunks: list[dict],
    answer: str,
    chat_history: list[dict] | None = None,
) -> dict:
  """Score Context Relevance, Faithfulness, and Answer Relevance (1-5)."""
  excerpts = "\n\n".join(
      f"[{i}] {c['source_file']} p.{c['page_number']}: {c['text'][:700]}"
      for i, c in enumerate(chunks[:4], start=1)
  )
  hist_ctx = ""
  if chat_history:
    hist_ctx = "Prior Turn: " + " | ".join(
        f"{m['role']}: {m['content']}" for m in chat_history[-2:]
    ) + "\n"
  user_msg = (
      f"{hist_ctx}Question: {question}\n\nRetrieved Context:\n{excerpts}\n\n"
      f"Generated Answer:\n{answer}"
  )
  try:
    raw, _ = llm_router.generate(user_msg, JUDGE_SYSTEM_PROMPT)
    parsed = _parse_json_response(raw) or {}
  except Exception as err:
    return {
        "context_relevance": None,
        "faithfulness": None,
        "answer_relevance": None,
        "notes": f"Judge error: {err}",
    }

  def _clamp(val):
    try:
      return max(1, min(5, int(val)))
    except Exception:
      return None

  return {
      "context_relevance": _clamp(parsed.get("context_relevance")),
      "faithfulness": _clamp(parsed.get("faithfulness")),
      "answer_relevance": _clamp(parsed.get("answer_relevance")),
      "notes": str(parsed.get("notes", "")).strip(),
  }


def evaluate_system(
    name: str,
    rag_engine,
    is_intelligent: bool,
    run_judge: bool = True,
) -> dict:
  """Benchmark either BaselineRAG or the full Stage 1-4 FastHybridRAG pipeline."""
  print(f"\n{'#' * 84}")
  print(f"EVALUATING: {name}")
  print(f"{'#' * 84}")

  answerable_total = 0
  retrieval_hits = 0
  citation_hits = 0
  routing_total = 0
  routing_hits = 0
  unanswerable_total = 0
  refusal_hits = 0
  crag_recoveries = 0
  latencies_ms: list[float] = []
  triad_scores = {"context_relevance": [], "faithfulness": [], "answer_relevance": []}
  records: list[dict] = []

  judge_router = rag_engine.llm_router

  for item in GOLDEN_TEST_SET:
    qid = item["id"]
    query = item["query"]
    q_type = item["type"]
    locked_domain = item.get("locked_domain")
    chat_history = item.get("chat_history")

    t0 = time.perf_counter()
    if is_intelligent:
      t_mode = item.get("transform_mode", "rewrite")
      chunks, tel = rag_engine.retrieve_intelligent(
          query,
          candidate_k=15,
          final_k=4,
          domain=locked_domain,
          auto_route=(locked_domain is None),
          transform_mode=t_mode,
          use_parent_child=True,
          reranker_model=ACCURATE_RERANK_MODEL,
          enable_cross_ref=True,
          exclude_index_pages=True,
          chat_history=chat_history,
          use_history=True,
          enable_crag=True,
          min_rerank_score=0.15,
      )
      ret_ms = tel["timings"]["total_ms"]
      plan = tel["plan"]
      crag = tel["crag"]
      effective_q = plan["standalone_query"]
      routed = plan["target_domains"]
      top_score = max((c["rerank_score"] for c in chunks), default=0.0)

      if crag.get("triggered") and top_score >= 0.15 > crag.get("initial_top_score", 0.0):
        crag_recoveries += 1

      if not chunks or top_score < 0.15:
        answer = (
            "The provided excerpts do not contain information to answer this"
            " question."
        )
        used_model = "Confidence Gate (Skipped LLM)"
      else:
        gen_dom = routed[0] if len(routed) == 1 and routed[0] != "all" else None
        ctx = rag_engine.build_context_block(chunks)
        user_prompt = (
            f"Context Excerpts:\n{ctx}\n\nQuestion: {effective_q}\n\n"
            "Answer using only the context excerpts above and include inline"
            " citations:"
        )
        answer, used_model = rag_engine._generate_with_fallback(
            user_prompt, domain=gen_dom
        )
    else:
      chunks = rag_engine.retrieve(query, top_k=4, domain=locked_domain)
      ret_ms = round((time.perf_counter() - t0) * 1000.0, 1)
      routed = [locked_domain or "all"]
      crag = {"triggered": False}
      ctx = rag_engine.build_context_block(chunks)
      user_prompt = (
          f"Context Excerpts:\n{ctx}\n\nQuestion: {query}\n\n"
          "Answer using only the context excerpts above and include inline"
          " citations:"
      )
      answer, used_model = rag_engine.llm_router.generate(
          user_prompt, build_system_prompt(locked_domain)
      )

    latencies_ms.append(ret_ms)

    triad = None
    if q_type == "answerable":
      answerable_total += 1
      hit = check_retrieval_hit(
          chunks, item["expected_keywords"], item["expected_files"]
      )
      has_citation = check_citation_compliance(answer)
      if hit:
        retrieval_hits += 1
      if has_citation:
        citation_hits += 1

      if is_intelligent and locked_domain is None:
        routing_total += 1
        exp_dom = item["expected_domain"]
        if exp_dom == "multi":
          route_ok = {"history_1926", "astronomy"}.issubset(set(routed))
        else:
          route_ok = exp_dom in routed
        if route_ok:
          routing_hits += 1

      if run_judge and chunks and not check_refusal(answer):
        triad = judge_rag_triad(
            judge_router,
            item["query"],
            chunks,
            answer,
            chat_history=chat_history,
        )
        for k in triad_scores:
          if triad.get(k) is not None:
            triad_scores[k].append(triad[k])
      elif run_judge:
        triad = {
            "context_relevance": 1,
            "faithfulness": 1,
            "answer_relevance": 1,
            "notes": "Refused an answerable question.",
        }
        for k in triad_scores:
          triad_scores[k].append(1)

      status = "PASS" if (hit and has_citation) else ("RETRIEVED_ONLY" if hit else "MISS")
    else:
      unanswerable_total += 1
      hit = check_refusal(answer)
      has_citation = False
      if hit:
        refusal_hits += 1
      status = "PASS (REFUSED)" if hit else "FAIL (HALLUCINATED)"

    print(
        f"  {qid:<22} | {status:<15} | {ret_ms:>6.1f} ms | routed={routed} |"
        f" model={used_model}"
    )

    records.append({
        "id": qid,
        "type": q_type,
        "query": query,
        "routed_domains": routed,
        "retrieval_ms": ret_ms,
        "retrieval_hit": hit,
        "citation_ok": has_citation,
        "crag_triggered": crag.get("triggered", False),
        "triad": triad,
        "status": status,
        "answer_preview": answer[:180].replace("\n", " "),
    })
    time.sleep(0.8)

  def _avg(vals: list[int]) -> str:
    return f"{sum(vals) / len(vals):.2f}/5" if vals else "N/A"

  return {
      "system": name,
      "retrieval_hit_rate": (
          f"{retrieval_hits}/{answerable_total}"
          f" ({retrieval_hits / answerable_total:.0%})"
      ),
      "citation_compliance": (
          f"{citation_hits}/{answerable_total}"
          f" ({citation_hits / answerable_total:.0%})"
      ),
      "routing_accuracy": (
          f"{routing_hits}/{routing_total}"
          f" ({routing_hits / routing_total:.0%})"
          if routing_total
          else "N/A (No Router)"
      ),
      "trap_refusal_accuracy": (
          f"{refusal_hits}/{unanswerable_total}"
          f" ({refusal_hits / unanswerable_total:.0%})"
      ),
      "crag_recoveries": crag_recoveries,
      "avg_context_relevance": _avg(triad_scores["context_relevance"]),
      "avg_faithfulness": _avg(triad_scores["faithfulness"]),
      "avg_answer_relevance": _avg(triad_scores["answer_relevance"]),
      "avg_retrieval_ms": round(sum(latencies_ms) / len(latencies_ms), 1),
      "records": records,
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Stage 5 Multi-Domain RAG Triad Eval")
  parser.add_argument(
      "--skip-judge",
      action="store_true",
      help="Skip LLM-as-a-Judge RAG Triad scoring for faster execution",
  )
  args = parser.parse_args()

  baseline = BaselineRAG()
  hybrid = FastHybridRAG()

  baseline_summary = evaluate_system(
      "Baseline Vector RAG (Flat 1500-char)",
      baseline,
      is_intelligent=False,
      run_judge=not args.skip_judge,
  )
  full_summary = evaluate_system(
      "Full Pipeline (Stages 1-4: Parent-Child + AutoRoute + MiniLM + CRAG)",
      hybrid,
      is_intelligent=True,
      run_judge=not args.skip_judge,
  )

  print("\n" + "=" * 92)
  print("STAGE 5 BENCHMARK: BASELINE vs. FULL MULTI-DOMAIN RAG PIPELINE (12 QUERIES)")
  print("=" * 92)
  print(f"{'Metric':<32} | {'Baseline Vector RAG':<26} | {'Full Pipeline (Stages 1-4)':<28}")
  print("-" * 92)
  for key, label in [
      ("retrieval_hit_rate", "Retrieval Hit Rate"),
      ("routing_accuracy", "Auto-Routing Accuracy"),
      ("citation_compliance", "Inline Citation Compliance"),
      ("trap_refusal_accuracy", "Trap Refusal (incl. Scoped)"),
      ("crag_recoveries", "CRAG Recoveries"),
      ("avg_context_relevance", "RAG Triad: Context Relevance"),
      ("avg_faithfulness", "RAG Triad: Faithfulness"),
      ("avg_answer_relevance", "RAG Triad: Answer Relevance"),
      ("avg_retrieval_ms", "Avg Retrieval/Plan Latency ms"),
  ]:
    print(
        f"{label:<32} | {str(baseline_summary[key]):<26} |"
        f" {str(full_summary[key]):<28}"
    )
  print("=" * 92)

  REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
  REPORT_PATH.write_text(
      json.dumps(
          {"baseline": baseline_summary, "full_pipeline": full_summary},
          indent=2,
          ensure_ascii=False,
      ),
      encoding="utf-8",
  )
  print(f"\nFull benchmark report saved to:\n{REPORT_PATH}")
