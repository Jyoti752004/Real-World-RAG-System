import os
import chromadb
from chromadb.config import Settings
from tqdm.auto import tqdm
from config import CONFIG
from embeddings import embed_query


def build_vector_store(chunks: list, embeddings) -> chromadb.Collection:
    os.makedirs(CONFIG["chroma_persist_dir"], exist_ok=True)
    client = chromadb.PersistentClient(
        path=CONFIG["chroma_persist_dir"],
        settings=Settings(anonymized_telemetry=False),
    )

    try:
        client.delete_collection(CONFIG["chroma_collection"])
        print("♻️  Cleared existing collection")
    except Exception:
        pass

    collection = client.create_collection(
        name=CONFIG["chroma_collection"],
        metadata={"hnsw:space": "cosine"},
    )

    BATCH = 5000
    for i in tqdm(range(0, len(chunks), BATCH), desc="Storing"):
        b = chunks[i:i + BATCH]
        collection.add(
            ids       =[c["id"]    for c in b],
            documents =[c["text"]  for c in b],
            embeddings=embeddings[i:i + BATCH].tolist(),
            metadatas =[{
                "domain":      c.get("domain",  ""),
                "source":      c.get("source",  ""),
                "question":    c.get("question","")[:500],
                "answer":      c.get("answer",  "")[:500],
                "chunk_index": str(c.get("chunk_index", 0)),
            } for c in b],
        )
    print(f"✅ Vector store ready — {collection.count()} chunks indexed")
    return collection


def load_vector_store() -> chromadb.Collection:
    client = chromadb.PersistentClient(
        path=CONFIG["chroma_persist_dir"],
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_collection(CONFIG["chroma_collection"])


def retrieve(query: str, collection: chromadb.Collection,
             top_k: int = None, domain_filter: str = None) -> list:
    k    = top_k or CONFIG["retrieval_top_k"]
    qvec = embed_query(query)
    where = {"domain": domain_filter} if domain_filter else None
    res   = collection.query(
        query_embeddings=[qvec.tolist()],
        n_results=k, where=where,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append({
            "text":     doc,
            "metadata": meta,
            "distance": dist,
            "score":    1.0 - dist,
        })
    return hits
