"""
Run this ONCE to load RAGBench, chunk, embed, and store in ChromaDB.
After this, app.py uses the saved vector store directly.

Usage:
    python build_index.py
"""

from config import CONFIG
from data_loader import load_ragbench
from security import filter_poisoned_docs
from embeddings import chunk_documents, embed_texts
from vector_store import build_vector_store

if __name__ == "__main__":
    print("=" * 60)
    print("Step 1 — Loading RAGBench dataset")
    print("=" * 60)
    raw_docs = load_ragbench(CONFIG)

    print("\n" + "=" * 60)
    print("Step 2 — Data Poisoning Scan")
    print("=" * 60)
    clean_docs, poisoned_docs = filter_poisoned_docs(raw_docs)

    print("\n" + "=" * 60)
    print("Step 3 — Chunking")
    print("=" * 60)
    chunks = chunk_documents(clean_docs)

    print("\n" + "=" * 60)
    print("Step 4 — Embedding")
    print("=" * 60)
    embeddings = embed_texts([c["text"] for c in chunks], CONFIG["embedding_batch_size"])
    print(f"✅ Embeddings shape: {embeddings.shape}")

    print("\n" + "=" * 60)
    print("Step 5 — Storing in ChromaDB")
    print("=" * 60)
    collection = build_vector_store(chunks, embeddings)

    print("\n🎉 Index built successfully! Run app.py to start the UI.")
