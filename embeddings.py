import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm.auto import tqdm
from config import CONFIG, DEVICE


# ── Load embedder ──────────────────────────────────────────────
print(f"Loading embedder: {CONFIG['embedding_model']}")
embedder = SentenceTransformer(CONFIG["embedding_model"], device=DEVICE)
print("✅ Embedder loaded")


def chunk_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CONFIG["chunk_size"],
        chunk_overlap=CONFIG["chunk_overlap"],
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunked = []
    for doc in tqdm(docs, desc="Chunking"):
        for i, text in enumerate(splitter.split_text(doc["text"])):
            chunked.append({
                **doc,
                "id":          f"{doc['id']}_c{i}",
                "text":        text,
                "chunk_index": i,
                "parent_id":   doc["id"],
            })
    avg = len(chunked) / max(len(docs), 1)
    print(f"✅ {len(docs)} docs → {len(chunked)} chunks (avg {avg:.1f} per doc)")
    return chunked


def embed_texts(texts: list, batch_size: int = 64) -> np.ndarray:
    vecs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[i:i + batch_size]
        vecs.append(embedder.encode(batch, convert_to_numpy=True, show_progress_bar=False))
    return np.vstack(vecs).astype("float32")


def embed_query(query: str) -> np.ndarray:
    return embedder.encode(query, convert_to_numpy=True).astype("float32")
