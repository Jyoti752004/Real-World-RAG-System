# 🔍 RAG Assistant Pro

Secure Retrieval-Augmented Generation over RAGBench — 5 Industry Domains.

## Pipeline
**Query → Injection Guard → Retrieve → Overflow Guard → Rerank → Generate → Evaluate**

## Tech Stack
| Component | Tool |
|-----------|------|
| Dataset | `rungalileo/ragbench` (HuggingFace) |
| Embeddings | `all-MiniLM-L6-v2` |
| Vector Store | ChromaDB |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Generator | Google Gemini 2.5 Flash |
| UI | Streamlit |

## Security Features
- 🛡️ Prompt Injection Defense
- ☣️ Data Poisoning Detection
- 📏 Token Overflow Protection
- ✅ Grounded Responses (anti-hallucination)

## Project Structure
```
rag_assistant_pro/
│
├── config.py          # All config and constants
├── data_loader.py     # Load RAGBench dataset
├── security.py        # Injection, poisoning, overflow guards
├── embeddings.py      # Chunking + embedding
├── vector_store.py    # ChromaDB store + retrieval
├── reranker.py        # Cross-encoder reranking
├── generator.py       # Gemini generation
├── evaluator.py       # Evaluation metrics
├── pipeline.py        # Full RAG pipeline
├── build_index.py     # Run once to build the index
├── app.py             # Streamlit UI
└── requirements.txt
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set your Google API key
In `generator.py`, set your key via environment variable:
```bash
export GOOGLE_API_KEY="your_key_here"
```

### 3. Build the index (run once)
```bash
python build_index.py
```

### 4. Launch the app
```bash
streamlit run app.py
```

## Domains Covered
- 🦠 covidqa — COVID-19 medical Q&A
- 🌍 hotpotqa — General knowledge
- 🔍 msmarco — Web search queries
- 💻 techqa — Technical support
- 💰 finqa — Financial Q&A
