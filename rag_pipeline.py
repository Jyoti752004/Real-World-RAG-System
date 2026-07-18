"""
Full RAG Pipeline — ties all modules together.
"""

from security import injection_guard, overflow_guard
from vector_store import retrieve
from reranker import rerank
from generator import generate
from evaluator import evaluate_extended


def rag_pipeline(
    query: str,
    collection,
    domain_filter: str = None,
    ground_truth: str = "",
    verbose: bool = True,
) -> dict:
    original_query = query

    # ── 1. Injection Guard ────────────────────────────────────
    sanitized_query, inj_report = injection_guard(query)
    if sanitized_query is None:
        return {
            "query":   query,
            "answer":  "⛔ Query blocked due to prompt injection attempt.",
            "metrics": {},
            "blocked": True,
        }
    query = sanitized_query

    # ── 2. Token Overflow Guard ───────────────────────────────
    candidates_raw = retrieve(query, collection, domain_filter=domain_filter)
    overflow_result = overflow_guard(query=query, contexts=candidates_raw)
    if overflow_result["safe_query"] is None:
        return {
            "query":   query,
            "answer":  "⛔ Query blocked due to token stuffing attempt.",
            "metrics": {},
            "blocked": True,
        }
    query = overflow_result["safe_query"]

    # ── 3. Retrieve → Rerank ──────────────────────────────────
    candidates   = retrieve(query, collection, domain_filter=domain_filter)
    top_contexts = rerank(query, candidates)

    # ── 4. Generate ───────────────────────────────────────────
    gen_out = generate(query, top_contexts)

    # ── 5. Evaluate ───────────────────────────────────────────
    scores = evaluate_extended(query, gen_out["answer"], top_contexts, ground_truth)

    if verbose:
        print("=" * 70)
        print(f"❓ Query: {original_query}")
        print("-" * 70)
        print(f"💬 Answer:\n{gen_out['answer']}")
        print("-" * 70)
        print("📄 Top passages:")
        for i, c in enumerate(top_contexts, 1):
            d = c["metadata"].get("domain", "?")
            s = c.get("rerank_score", 0)
            print(f"  [{i}] domain={d} | rerank={s:.3f}")
            print(f"       {c['text'][:200]}...")
        print("-" * 70)
        print("📊 Metrics:")
        for k, v in scores.items():
            bar = "█" * int(v * 20)
            print(f"  {k:30s}: {v:.4f}  |{bar:<20}|")
        print(f"🔢 Tokens — in: {gen_out['input_tokens']} | out: {gen_out['output_tokens']}")
        print("=" * 70)

    return {
        "query":         original_query,
        "answer":        gen_out["answer"],
        "contexts":      top_contexts,
        "metrics":       scores,
        "input_tokens":  gen_out["input_tokens"],
        "output_tokens": gen_out["output_tokens"],
        "blocked":       False,
    }
