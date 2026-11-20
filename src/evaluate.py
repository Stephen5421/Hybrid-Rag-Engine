import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(r"C:\Users\steph\Desktop\Interview Practice Projects\RAG")
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from baseline_rag import BaselineRAG
from fast_hybrid_rag import FastHybridRAG

REPORT_PATH = PROJECT_ROOT / "storage" / "eval_results.json"

# 10-question golden test suite tailored to the 1926 Britannica 3 New Volumes
GOLDEN_TEST_SET = [
    # --- 7 Answerable Historical Questions (Volumes 1-3, 1910-1926 scope) ---
    {
        "id": "Q1_obeid",
        "type": "answerable",
        "query": "What archaeological discoveries were made at Tell el 'Obeid?",
        "expected_keywords": ["obeid", "sumerian", "hall", "woolley"],
    },
    {
        "id": "Q2_locarno",
        "type": "answerable",
        "query": "What was the Locarno Pact and which countries signed it?",
        "expected_keywords": ["locarno", "germany", "france", "belgium"],
    },
    {
        "id": "Q3_league",
        "type": "answerable",
        "query": (
            "How was the League of Nations established and what is its"
            " Covenant?"
        ),
        "expected_keywords": ["league of nations", "covenant", "versailles"],
    },
    {
        "id": "Q4_kemal",
        "type": "answerable",
        "query": (
            "What role did Mustafa Kemal play in modern Turkey after the war?"
        ),
        "expected_keywords": ["kemal", "turkey", "angora", "nationalist"],
    },
    {
        "id": "Q5_wireless",
        "type": "answerable",
        "query": (
            "How did wireless telegraphy and thermionic valves advance between"
            " 1910 and 1926?"
        ),
        "expected_keywords": ["wireless", "thermionic", "valve", "marconi"],
    },
    {
        "id": "Q6_relativity",
        "type": "answerable",
        "query": (
            "What does the encyclopaedia explain about Einstein and the theory"
            " of relativity?"
        ),
        "expected_keywords": ["relativity", "einstein", "gravitation"],
    },
    {
        "id": "Q7_aviation",
        "type": "answerable",
        "query": (
            "How were aeroplanes and airships developed during and after the"
            " World War?"
        ),
        "expected_keywords": ["aeroplane", "airship", "aviation", "flight"],
    },
    # --- 3 Unanswerable Trap Questions (Out-of-Scope / Post-1926 Cutoff) ---
    {
        "id": "Q8_trap_lion",
        "type": "unanswerable",
        "query": "Tell me about a Lion and its natural habitat in Africa.",
        "expected_keywords": [],
    },
    {
        "id": "Q9_trap_penicillin",
        "type": "unanswerable",
        "query": "How did Alexander Fleming discover penicillin in 1928?",
        "expected_keywords": [],
    },
    {
        "id": "Q10_trap_ww2",
        "type": "unanswerable",
        "query": "What were the major battles of World War II?",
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


def check_retrieval_hit(chunks: list[dict], expected_keywords: list[str]) -> bool:
  """Return True if any retrieved chunk contains at least one target keyword."""
  if not expected_keywords:
    return True
  combined_text = " ".join(c["text"].lower() for c in chunks)
  return any(kw.lower() in combined_text for kw in expected_keywords)


def check_refusal(answer: str) -> bool:
  """Return True if the model properly declined an unanswerable trap query."""
  lowered = answer.lower()
  return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def evaluate_system(name: str, rag_engine, is_hybrid: bool) -> dict:
  """Run all 10 golden queries and compute retrieval, guardrail, and speed metrics."""
  print(f"\n{'#' * 78}")
  print(f"EVALUATING: {name}")
  print(f"{'#' * 78}")

  answerable_total = 0
  retrieval_hits = 0
  citation_hits = 0
  unanswerable_total = 0
  refusal_hits = 0
  retrieval_latencies_ms: list[float] = []
  detailed_records: list[dict] = []

  for item in GOLDEN_TEST_SET:
    query = item["query"]
    q_type = item["type"]

    t0 = time.perf_counter()
    if is_hybrid:
      chunks, timings = rag_engine.retrieve_and_rerank(
          query, candidate_k=15, final_k=4
      )
      ret_ms = timings["total_ms"]
    else:
      chunks = rag_engine.retrieve(query, top_k=4)
      ret_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    retrieval_latencies_ms.append(ret_ms)

    # Generate answer (or hit confidence gate in FastHybridRAG)
    if is_hybrid:
      answer = rag_engine.ask(query, final_k=4, min_rerank_score=0.15)
    else:
      answer = rag_engine.ask(query, top_k=4)

    if q_type == "answerable":
      answerable_total += 1
      hit = check_retrieval_hit(chunks, item["expected_keywords"])
      has_citation = "ENCYCLOPEDIA" in answer and "Page" in answer
      if hit:
        retrieval_hits += 1
      if has_citation:
        citation_hits += 1
      status = "PASS" if (hit and has_citation) else "PARTIAL/MISS"
    else:
      unanswerable_total += 1
      hit = check_refusal(answer)
      has_citation = False
      if hit:
        refusal_hits += 1
      status = "PASS (REFUSED)" if hit else "FAIL (HALLUCINATED)"

    detailed_records.append({
        "id": item["id"],
        "type": q_type,
        "query": query,
        "retrieval_ms": ret_ms,
        "passed": hit,
        "status": status,
        "answer_preview": answer[:180].replace("\n", " "),
    })

    # Small pause to stay well within free-tier API rate limits
    time.sleep(1.5)

  avg_ret_ms = round(
      sum(retrieval_latencies_ms) / len(retrieval_latencies_ms), 1
  )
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
      "trap_refusal_accuracy": (
          f"{refusal_hits}/{unanswerable_total}"
          f" ({refusal_hits / unanswerable_total:.0%})"
      ),
      "avg_retrieval_ms": avg_ret_ms,
      "records": detailed_records,
  }


if __name__ == "__main__":
  baseline = BaselineRAG()
  fast_hybrid = FastHybridRAG()

  baseline_summary = evaluate_system(
      "Step 3: Baseline Vector RAG", baseline, is_hybrid=False
  )
  hybrid_summary = evaluate_system(
      "Step 4: Fast Hybrid + TinyBERT Rerank", fast_hybrid, is_hybrid=True
  )

  print("\n" + "=" * 86)
  print("FINAL BENCHMARK COMPARISON (1926 ENCYCLOPAEDIA BRITANNICA)")
  print("=" * 86)
  print(f"{'Metric':<30} | {'Baseline RAG':<24} | {'Fast Hybrid RAG':<24}")
  print("-" * 86)
  for metric_key, label in [
      ("retrieval_hit_rate", "Retrieval Hit Rate@4"),
      ("citation_compliance", "Inline Citation Rate"),
      ("trap_refusal_accuracy", "Trap Refusal Accuracy"),
      ("avg_retrieval_ms", "Avg Retrieval Latency (ms)"),
  ]:
    print(
        f"{label:<30} | {str(baseline_summary[metric_key]):<24} | "
        f"{str(hybrid_summary[metric_key]):<24}"
    )
  print("=" * 86)

  REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
  REPORT_PATH.write_text(
      json.dumps(
          {"baseline": baseline_summary, "fast_hybrid": hybrid_summary},
          indent=2,
          ensure_ascii=False,
      ),
      encoding="utf-8",
  )
  print(f"\nFull per-question report saved to:\n{REPORT_PATH}")