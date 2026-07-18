import re
import math
from difflib import SequenceMatcher
from collections import Counter


def _tok(text: str) -> list:
    return re.findall(r"\b\w+\b", text.lower())


def _tok_set(text: str) -> set:
    return set(re.findall(r"\b\w+\b", text.lower()))


def _f1(pred: str, ref: str) -> float:
    p, r = _tok_set(pred), _tok_set(ref)
    if not p or not r:
        return 0.0
    c = p & r
    prec, rec = len(c) / len(p), len(c) / len(r)
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def bleu_score(pred: str, ref: str, max_n: int = 2) -> float:
    pred_tok, ref_tok = _tok(pred), _tok(ref)
    if not pred_tok:
        return 0.0
    scores = []
    for n in range(1, max_n + 1):
        pred_ng = Counter(tuple(pred_tok[i:i+n]) for i in range(len(pred_tok)-n+1))
        ref_ng  = Counter(tuple(ref_tok[i:i+n])  for i in range(len(ref_tok)-n+1))
        clip    = sum(min(cnt, ref_ng[ng]) for ng, cnt in pred_ng.items())
        total   = max(sum(pred_ng.values()), 1)
        scores.append(clip / total)
    bp  = min(1.0, math.exp(1 - len(ref_tok) / max(len(pred_tok), 1)))
    geo = math.exp(sum(math.log(s + 1e-10) for s in scores) / len(scores))
    return round(bp * geo, 4)


def rouge_l(pred: str, ref: str) -> float:
    p, r = _tok(pred), _tok(ref)
    if not p or not r:
        return 0.0
    lcs  = SequenceMatcher(None, p, r).find_longest_match(0, len(p), 0, len(r)).size
    prec = lcs / len(p)
    rec  = lcs / len(r)
    return round(2 * prec * rec / (prec + rec + 1e-10), 4)


def exact_match(pred: str, ref: str) -> int:
    return int(pred.strip().lower() == ref.strip().lower())


def precision_at_k(retrieved_ids: list, relevant_ids: set, k: int) -> float:
    top_k = retrieved_ids[:k]
    hits  = sum(1 for rid in top_k if rid in relevant_ids)
    return round(hits / k, 4)


def recall_at_k(retrieved_ids: list, relevant_ids: set, k: int) -> float:
    top_k = retrieved_ids[:k]
    hits  = sum(1 for rid in top_k if rid in relevant_ids)
    return round(hits / max(len(relevant_ids), 1), 4)


def mean_reciprocal_rank(retrieved_ids: list, relevant_ids: set) -> float:
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return round(1.0 / rank, 4)
    return 0.0


def ndcg_at_k(retrieved_ids: list, relevant_ids: set, k: int) -> float:
    dcg  = sum(1 / math.log2(i + 2) for i, rid in enumerate(retrieved_ids[:k]) if rid in relevant_ids)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant_ids), k)))
    return round(dcg / max(idcg, 1e-10), 4)


def hallucination_score(answer: str, contexts: list) -> dict:
    ctx_tokens = _tok_set(" ".join(c["text"] for c in contexts))
    ans_tokens = _tok_set(answer)
    stopwords  = {"the","a","an","is","are","was","were","to","of","in","and","or","it","its","this","that","with","for","on","at","by"}
    ans_content = ans_tokens - stopwords
    if not ans_content:
        return {"hallucination_ratio": 0.0, "unsupported_tokens": [], "grounding_score": 1.0, "is_hallucinated": False}
    unsupported = [t for t in ans_content if t not in ctx_tokens]
    h_ratio = round(len(unsupported) / len(ans_content), 4)
    return {
        "hallucination_ratio": h_ratio,
        "grounding_score":     round(1.0 - h_ratio, 4),
        "unsupported_tokens":  unsupported[:20],
        "is_hallucinated":     h_ratio > 0.4,
    }


def evaluate_extended(
    query: str,
    answer: str,
    contexts: list,
    ground_truth: str = "",
    retrieved_ids: list = None,
    relevant_ids: list = None,
    k: int = 5,
) -> dict:
    ctx_texts  = [c["text"] for c in contexts]
    joined_ctx = " ".join(ctx_texts)

    q_set, a_set = _tok_set(query), _tok_set(answer)
    ctx_set, gt_set = _tok_set(joined_ctx), _tok_set(ground_truth)

    ctx_relevance = round(len(q_set & ctx_set) / max(len(q_set), 1), 4)
    faithfulness  = round(len(a_set & ctx_set) / max(len(a_set), 1), 4)
    completeness  = round(len(a_set & gt_set)  / max(len(gt_set), 1), 4) if ground_truth else 0.0

    metrics = {
        "context_relevance":   ctx_relevance,
        "answer_faithfulness": faithfulness,
        "answer_completeness": completeness,
        "lexical_diversity":   round(len(set(answer.lower().split())) / max(len(answer.split()), 1), 4),
        "context_coverage":    round(
            len(_tok_set(answer) & _tok_set(" ".join(c["text"] for c in contexts))) /
            max(len(_tok_set(answer)), 1), 4
        ),
        "avg_rerank_score":    round(
            sum(c.get("rerank_score", 0) for c in contexts) / max(len(contexts), 1), 4
        ),
        "refusal_rate": int(any(p in answer.lower() for p in [
            "don't have enough", "not enough information"
        ])),
    }

    if retrieved_ids and relevant_ids:
        rel_set = set(relevant_ids)
        metrics["precision_at_k"] = precision_at_k(retrieved_ids, rel_set, k)
        metrics["recall_at_k"]    = recall_at_k(retrieved_ids, rel_set, k)
        metrics["mrr"]            = mean_reciprocal_rank(retrieved_ids, rel_set)
        metrics["ndcg_at_k"]      = ndcg_at_k(retrieved_ids, rel_set, k)

    return metrics
