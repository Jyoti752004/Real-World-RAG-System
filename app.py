"""
Streamlit UI for RAG Assistant Pro.
Run: streamlit run app.py
"""

import streamlit as st
from vector_store import load_vector_store
from rag_pipeline import rag_pipeline

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Assistant Pro",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 2rem; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #030d0d 0%, #051412 50%, #040f0e 100%);
    border-right: 1px solid rgba(0, 150, 130, 0.25);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

.hero-title {
    font-size: 2.6rem; font-weight: 800;
    background: linear-gradient(135deg, #ffffff 0%, #5eead4 40%, #2dd4bf 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; text-align: center; margin-bottom: 0.6rem;
}
.hero-sub { font-size: 0.95rem; color: #94a3b8; text-align: center; margin-bottom: 1.5rem; }
.hero-badge {
    display: flex; justify-content: center;
    margin-bottom: 1rem;
}
.badge {
    background: rgba(0,180,150,0.12); border: 1px solid rgba(0,180,150,0.4);
    color: #2dd4bf; border-radius: 20px; padding: 4px 14px;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
}
.pills-row { display: flex; justify-content: center; flex-wrap: wrap; gap: 10px; margin-bottom: 2rem; }
.pill { display: inline-flex; align-items: center; gap: 6px; padding: 6px 14px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; border: 1px solid; }
.pill-blue  { background: rgba(59,130,246,0.1); border-color: rgba(59,130,246,0.4); color: #93c5fd; }
.pill-purple{ background: rgba(139,92,246,0.1); border-color: rgba(139,92,246,0.4); color: #c4b5fd; }
.pill-pink  { background: rgba(236,72,153,0.1); border-color: rgba(236,72,153,0.35); color: #f9a8d4; }
.pill-teal  { background: rgba(20,184,166,0.1); border-color: rgba(20,184,166,0.35); color: #5eead4; }

.pipeline-row { display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 4px; margin-bottom: 2rem; }
.pipe-box { padding: 6px 14px; border-radius: 8px; font-size: 0.72rem; font-weight: 600; background: rgba(0,35,30,0.85); border: 1px solid rgba(0,180,150,0.35); color: #5eead4; }
.pipe-arrow { font-size: 0.8rem; color: #0d9e8a; padding: 0 2px; }

.answer-card { background: rgba(15,12,41,0.75); border: 1px solid rgba(99,102,241,0.3); border-radius: 14px; padding: 1.4rem 1.6rem; margin-bottom: 1.4rem; }
.answer-header { font-size: 0.72rem; font-weight: 700; color: #818cf8; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 0.9rem; }
.answer-body { color: #e2e8f0; font-size: 0.95rem; line-height: 1.7; }

.metrics-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 1.4rem; }
.metric-card { background: rgba(15,12,41,0.6); border: 1px solid rgba(99,102,241,0.2); border-radius: 12px; padding: 1rem; text-align: center; }
.metric-val { font-size: 1.6rem; font-weight: 800; background: linear-gradient(135deg, #818cf8, #c084fc); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; }
.metric-label { font-size: 0.7rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.07em; margin-top: 4px; }

.passage-card { background: rgba(15,12,41,0.55); border: 1px solid rgba(99,102,241,0.2); border-radius: 10px; padding: 1rem 1.2rem; margin-bottom: 0.8rem; }
.passage-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.55rem; font-size: 0.72rem; font-weight: 600; }
.passage-domain { background: rgba(99,102,241,0.15); border: 1px solid rgba(99,102,241,0.3); border-radius: 6px; padding: 2px 10px; color: #a5b4fc; }
.passage-score { color: #22d3ee; font-family: monospace; }
.passage-text { font-size: 0.82rem; color: #94a3b8; line-height: 1.6; }

.blocked-card { background: rgba(239,68,68,0.08); border: 1px solid rgba(239,68,68,0.35); border-radius: 12px; padding: 1.2rem 1.4rem; color: #fca5a5; font-size: 0.9rem; margin-bottom: 1.2rem; }
.section-label { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; color: #64748b; margin-bottom: 0.6rem; }

.stApp {
    background:
        radial-gradient(ellipse at 15% 20%, rgba(0,80,80,0.45) 0%, transparent 50%),
        radial-gradient(ellipse at 85% 80%, rgba(0,100,90,0.4) 0%, transparent 50%),
        linear-gradient(135deg, #040d0d 0%, #060f14 30%, #050b10 60%, #04100e 100%);
}
.stButton > button {
    background: linear-gradient(135deg, #0a7c6e 0%, #0d9e8a 100%) !important;
    color: white !important; border: none !important; border-radius: 10px !important;
    padding: 8px 16px !important; font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────
if "query_history" not in st.session_state:
    st.session_state.query_history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_query" not in st.session_state:
    st.session_state.last_query = ""

# ── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1.2rem 1rem 0.5rem; border-bottom:1px solid rgba(99,102,241,0.3); margin-bottom:1rem;">
        <div style="font-size:1rem;font-weight:700;background:linear-gradient(90deg,#2dd4bf,#5eead4);
             -webkit-background-clip:text;-webkit-text-fill-color:transparent;">🤖 RAG Assistant Pro</div>
        <div style="font-size:0.65rem;color:#94a3b8;">Powered by Gemini 2.5 Flash</div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("＋  New Chat", use_container_width=True):
        st.session_state.last_result = None
        st.session_state.last_query  = ""
        st.rerun()

    st.markdown("""
    <div style="margin:1.2rem 0.5rem 0;padding:0.8rem;background:rgba(0,25,22,0.7);
         border:1px solid rgba(0,150,130,0.3);border-radius:10px;">
        <div style="font-size:0.65rem;font-weight:600;letter-spacing:0.08em;text-transform:uppercase;color:#64748b;margin-bottom:0.6rem;">System Status</div>
        <div style="font-size:0.72rem;display:flex;justify-content:space-between;margin-bottom:0.35rem;">
            <span style="color:#94a3b8;">● Embedder</span><span style="color:#818cf8;">all-MiniLM-L6-v2</span>
        </div>
        <div style="font-size:0.72rem;display:flex;justify-content:space-between;margin-bottom:0.35rem;">
            <span style="color:#94a3b8;">● LLM</span><span style="color:#818cf8;">gemini-2.5-flash</span>
        </div>
        <div style="font-size:0.72rem;display:flex;justify-content:space-between;margin-bottom:0.35rem;">
            <span style="color:#94a3b8;">● Reranker</span><span style="color:#818cf8;">ms-marco-L6-v2</span>
        </div>
        <div style="font-size:0.72rem;display:flex;justify-content:space-between;margin-bottom:0.35rem;">
            <span style="color:#94a3b8;">● Vector DB</span><span style="color:#818cf8;">ChromaDB</span>
        </div>
        <div style="font-size:0.72rem;display:flex;justify-content:space-between;">
            <span style="color:#94a3b8;">● Top-K</span><span style="color:#818cf8;">10</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Hero ───────────────────────────────────────────────────────
st.markdown('<div class="hero-badge"><span class="badge">⚡ Secured Pipeline v2.0</span></div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">RAG Assistant Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Secure Retrieval-Augmented Generation over RAGBench</div>', unsafe_allow_html=True)

st.markdown("""
<div class="pills-row">
    <span class="pill pill-blue">🛡️ Prompt Injection Defense</span>
    <span class="pill pill-purple">✅ Grounded Responses</span>
    <span class="pill pill-pink">🔁 Cross-Encoder Reranking</span>
    <span class="pill pill-teal">🔒 Token Overflow Protection</span>
</div>
<div class="pipeline-row">
    <span class="pipe-box">Query</span><span class="pipe-arrow">→</span>
    <span class="pipe-box">Injection Guard</span><span class="pipe-arrow">→</span>
    <span class="pipe-box">Retrieve</span><span class="pipe-arrow">→</span>
    <span class="pipe-box">Overflow Guard</span><span class="pipe-arrow">→</span>
    <span class="pipe-box">Rerank</span><span class="pipe-arrow">→</span>
    <span class="pipe-box">Generate</span><span class="pipe-arrow">→</span>
    <span class="pipe-box">Evaluate</span>
</div>
""", unsafe_allow_html=True)

# ── Input ──────────────────────────────────────────────────────
st.markdown('<div style="font-size:0.72rem;font-weight:600;color:#64748b;letter-spacing:0.07em;text-transform:uppercase;margin-bottom:0.4rem;">Ask anything from the knowledge base</div>', unsafe_allow_html=True)
query = st.text_area("", placeholder="e.g. How do earthquakes occur? What causes plate tectonics?", height=90, label_visibility="collapsed")

_, col_btn = st.columns([8, 1])
with col_btn:
    send = st.button("↑ Send")

# ── Load collection ────────────────────────────────────────────
@st.cache_resource(show_spinner="Connecting to vector store…")
def get_collection():
    return load_vector_store()

# ── Run ────────────────────────────────────────────────────────
if send:
    if not query.strip():
        st.markdown('<div class="blocked-card">⚠️ Please enter a question.</div>', unsafe_allow_html=True)
    else:
        with st.spinner("🔍 Searching and generating answer…"):
            collection = get_collection()
            result = rag_pipeline(query, collection)
        st.session_state.last_result = result
        st.session_state.last_query  = query
        if query not in st.session_state.query_history:
            st.session_state.query_history.append(query)
        st.rerun()

# ── Results ────────────────────────────────────────────────────
if st.session_state.last_result:
    result = st.session_state.last_result

    if result.get("blocked"):
        st.markdown(f'<div class="blocked-card"><strong>🚫 Blocked</strong><br>{result["answer"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="answer-card">
            <div class="answer-header">🤖 Answer</div>
            <div class="answer-body">{result['answer']}</div>
        </div>
        """, unsafe_allow_html=True)

        m = result["metrics"]
        refused_text  = "Yes" if m.get("refusal_rate") else "No"
        refused_color = "#f87171" if m.get("refusal_rate") else "#34d399"

        st.markdown('<div class="section-label">📊 Evaluation Metrics</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metrics-row">
            <div class="metric-card">
                <div class="metric-val">{m.get('context_coverage', 0):.2f}</div>
                <div class="metric-label">Context Coverage</div>
            </div>
            <div class="metric-card">
                <div class="metric-val">{m.get('answer_faithfulness', 0):.2f}</div>
                <div class="metric-label">Answer Faithfulness</div>
            </div>
            <div class="metric-card">
                <div class="metric-val" style="color:{refused_color};-webkit-text-fill-color:{refused_color};">{refused_text}</div>
                <div class="metric-label">Refused to Answer</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if result.get("contexts"):
            st.markdown('<div class="section-label">📄 Retrieved Passages</div>', unsafe_allow_html=True)
            for i, ctx in enumerate(result["contexts"], 1):
                domain = ctx["metadata"].get("domain", "unknown")
                score  = ctx.get("rerank_score", 0)
                text   = ctx["text"][:400] + "…" if len(ctx["text"]) > 400 else ctx["text"]
                st.markdown(f"""
                <div class="passage-card">
                    <div class="passage-header">
                        <span class="passage-domain">#{i} · {domain}</span>
                        <span class="passage-score">Score: {score:.3f}</span>
                    </div>
                    <div class="passage-text">{text}</div>
                </div>
                """, unsafe_allow_html=True)
