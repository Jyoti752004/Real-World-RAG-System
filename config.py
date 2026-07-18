import torch

CONFIG = {
    # Dataset
    "domains": ["covidqa", "hotpotqa", "msmarco", "techqa", "finqa"],
    "split": "train",
    "max_samples_per_domain": 200,

    # Chunking
    "chunk_size": 512,
    "chunk_overlap": 64,

    # Embeddings
    "embedding_model": "all-MiniLM-L6-v2",
    "embedding_batch_size": 64,

    # ChromaDB
    "chroma_collection": "ragbench_all",
    "chroma_persist_dir": "./chroma_db",  # change to your local path

    # Retrieval
    "retrieval_top_k": 10,
    "rerank_top_k": 3,

    # Reranker
    "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",

    # Generation
    "gemini_model": "gemini-2.5-flash",
    "top_p": 0.9,
    "top_k": 5,
    "temperature": 0.2,
    "max_output_tokens": 1024,
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOKEN_LIMITS = {
    "max_query_tokens": 200,
    "max_context_tokens": 2000,
    "max_doc_tokens": 400,
    "max_total_prompt": 3000,
    "gemini_context_window": 8192,
}

RISK_THRESHOLD = 0.3
