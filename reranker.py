from sentence_transformers import CrossEncoder
from config import CONFIG, DEVICE

print(f"Loading reranker: {CONFIG['reranker_model']}")
reranker = CrossEncoder(CONFIG["reranker_model"], device=DEVICE)
print("✅ Reranker loaded")


def rerank(query: str, candidates: list, top_k: int = None) -> list:
    k = top_k or CONFIG["rerank_top_k"]
    if not candidates:
        return []
    scores = reranker.predict([(query, c["text"]) for c in candidates])
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:k]
