"""
app.py - Streamlit web UI for RAG Document Q&A.

Users upload .txt / .pdf / .docx files directly from their laptop.
No pre-loaded documents required.

Run: streamlit run app.py
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import logging
import sys
import hashlib
from pathlib import Path
from datetime import datetime
from typing import List, Tuple

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from src.config import config
from src.data_pipeline import ingestion
from src.data_pipeline import chunking
from src.data_pipeline import embeddings as emb_module
from src.data_pipeline import vectorstore as vs_module
from src.qa_pipeline import retrieval as ret_module
from src.qa_pipeline import generation as gen_module
from src.utils import history
from langchain.schema import Document
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

# ── Page setup ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="DocMind — RAG Q&A",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600&display=swap');

/* ── Global Reset ──────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Outfit', 'Inter', sans-serif !important;
    background-color: #05070a !important;
}

/* ── App Background ─────────────────────────────────────────────── */
.stApp {
    background: radial-gradient(circle at 50% 0%, #151921 0%, #05070a 100%) !important;
}

/* ── Sidebar ─────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background-color: #080a0f !important;
    border-right: 1px solid rgba(129, 140, 248, 0.1) !important;
    box-shadow: 10px 0 30px rgba(0,0,0,0.5) !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 1rem !important;
}
[data-testid="stSidebar"] * { color: #94a3b8 !important; }
[data-testid="stSidebar"] h2 { color: #f8fafc !important; font-weight: 700 !important; letter-spacing: -0.02em !important; }

/* ── Chat area background ─────────────────────────────────────────── */
[data-testid="stChatMessageContent"] {
    background-color: rgba(13, 17, 23, 0.6) !important;
    border-radius: 20px !important;
    padding: 16px 20px !important;
    backdrop-filter: blur(20px) saturate(180%);
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
    box-shadow: 0 10px 30px rgba(0,0,0,0.1) !important;
}

/* ── User message bubble ─────────────────────────────────────────── */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    background: linear-gradient(135deg, rgba(79, 70, 229, 0.2), rgba(124, 58, 237, 0.1)) !important;
    border: 1px solid rgba(129, 140, 248, 0.2) !important;
}

/* ── Assistant bubble ────────────────────────────────────────────── */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
    background: rgba(30, 41, 59, 0.4) !important;
    border: 1px solid rgba(255, 255, 255, 0.03) !important;
}

/* ── Chat Input ─────────────────────────────────────────────────── */
[data-testid="stChatInput"] {
    background-color: rgba(8, 10, 15, 0.8) !important;
    border: 1px solid rgba(129, 140, 248, 0.15) !important;
    border-radius: 24px !important;
    backdrop-filter: blur(20px);
    box-shadow: 0 -10px 50px rgba(0,0,0,0.4) !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: rgba(129, 140, 248, 0.5) !important;
    box-shadow: 0 0 40px rgba(99, 102, 241, 0.2) !important;
}

/* ── Buttons ──────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 14px !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
    padding: 12px 24px !important;
    transition: all 0.4s cubic-bezier(0.23, 1, 0.32, 1) !important;
    box-shadow: 0 4px 20px rgba(79, 70, 229, 0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) scale(1.02) !important;
    box-shadow: 0 10px 30px rgba(79, 70, 229, 0.5) !important;
}

/* ── Expander ─────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: rgba(15, 23, 42, 0.3) !important;
    border: 1px solid rgba(255,255,255,0.05) !important;
    border-radius: 16px !important;
}

/* ── Status Pills ──────────────────────────────────── */
.pill-green  { background: rgba(16, 185, 129, 0.1); color: #10b981; 
               padding: 4px 14px; border-radius: 20px; font-size: 0.82em;
               font-weight: 500; border: 1px solid rgba(16, 185, 129, 0.2); }
.pill-orange { background: rgba(245, 158, 11, 0.1); color: #f59e0b; 
               padding: 4px 14px; border-radius: 20px; font-size: 0.82em;
               font-weight: 500; border: 1px solid rgba(245, 158, 11, 0.2); }

/* ── Info/success/error boxes ────────────────────────── */
[data-testid="stAlert"] {
    border-radius: 12px !important;
    border: 1px solid rgba(129, 140, 248, 0.2) !important;
    background-color: rgba(13, 17, 23, 0.4) !important;
}

/* ── Divider ─────────────────────────────────────────── */
hr { border-color: rgba(129, 140, 248, 0.1) !important; }

/* ── Spinner ─────────────────────────────────────────── */
[data-testid="stSpinner"] { color: #818cf8 !important; }

/* ── Scrollbar ────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: rgba(15, 23, 42, 0.5); }
::-webkit-scrollbar-thumb { background: rgba(129, 140, 248, 0.3); border-radius: 10px; }
::-webkit-scrollbar-thumb:hover { background: rgba(129, 140, 248, 0.5); }

/* ── Animations ───────────────────────────────────────────────────── */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}
div[data-testid="stChatMessage"] {
    animation: fadeIn 0.5s ease forwards;
}

/* ── Thinking Pulse ────────────────────────────────── */
.thinking-container {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px;
    color: #94a3b8;
}
.brain-icon {
    font-size: 1.5rem;
    animation: pulse-brain 1.5s infinite ease-in-out;
}
@keyframes pulse-brain {
    0% { transform: scale(1); filter: drop-shadow(0 0 0px rgba(129, 140, 248, 0)); }
    50% { transform: scale(1.15); filter: drop-shadow(0 0 8px rgba(129, 140, 248, 0.6)); }
    100% { transform: scale(1); filter: drop-shadow(0 0 0px rgba(129, 140, 248, 0)); }
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _file_hash(uploaded_files) -> str:
    """Stable hash of the current upload set for cache-busting."""
    h = hashlib.md5()
    for f in sorted(uploaded_files, key=lambda x: x.name):
        h.update(f.name.encode())
        h.update(str(f.size).encode())
    return h.hexdigest()[:12]


@st.cache_resource(show_spinner=False)
def _get_embed_model():
    return emb_module.get_embedding_model()


@st.cache_resource(show_spinner=False)
def _get_llm():
    return gen_module.get_llm()


@st.cache_resource(show_spinner=False)
def _build_vectorstore(file_hash: str, file_data: List[Tuple[str, bytes]]):
    """Build FAISS + BM25 indexes from uploaded file bytes. Cached by file_hash."""
    docs   = ingestion.load_from_uploads(file_data)
    chunks = chunking.split_documents(docs)
    embed  = _get_embed_model()
    vs     = vs_module.build_and_save_index(chunks, embed, index_name=f"session_{file_hash}")
    # Build BM25 index over all chunks for hybrid search
    bm25   = BM25Okapi([c.page_content.lower().split() for c in chunks])
    return vs, bm25, chunks, len(docs), len(chunks)


# ── Session State init ────────────────────────────────────────────────────────

if "messages"        not in st.session_state: st.session_state.messages = []
if "vectorstore"     not in st.session_state: st.session_state.vectorstore = None
if "indexed_files"   not in st.session_state: st.session_state.indexed_files = []
if "current_hash"    not in st.session_state: st.session_state.current_hash = ""
if "index_stats"     not in st.session_state: st.session_state.index_stats = {}
if "chat_history"    not in st.session_state: st.session_state.chat_history = []  # List[gen_module.ChatTurn]
if "bm25_index"      not in st.session_state: st.session_state.bm25_index = None
if "all_chunks"      not in st.session_state: st.session_state.all_chunks = None
if "session_id"      not in st.session_state: st.session_state.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📂 Upload Documents")
    st.caption("Upload up to 5 files (choose one by one). Supported: **.txt  .pdf  .docx**")

    uploaded = st.file_uploader(
        label="Drag & drop or click to browse",
        type=["txt", "pdf", "docx"],
        accept_multiple_files=True,
        help="Upload the documents you want to ask questions about.",
        label_visibility="collapsed",
    )

    keys_ok = bool(config.GEMINI_API_KEY)

    if uploaded and keys_ok:
        if len(uploaded) > 5:
            st.error("⚠️ Over limit! Please remove some files to keep under 5 documents.")
        else:
            new_hash = _file_hash(uploaded)
            if new_hash != st.session_state.current_hash:
                st.info(f"📁 {len(uploaded)} document(s) loaded. Ready to index!")
                if st.button("🚀 Done (Start Indexing)", use_container_width=True):
                    with st.spinner(f"Indexing {len(uploaded)} file(s) …"):
                        try:
                            file_data = [(f.name, f.read()) for f in uploaded]
                            vs, bm25, all_chunks, n_docs, n_chunks = _build_vectorstore(new_hash, file_data)
                            st.session_state.vectorstore   = vs
                            st.session_state.bm25_index    = bm25
                            st.session_state.all_chunks    = all_chunks
                            st.session_state.indexed_files = [f.name for f in uploaded]
                            st.session_state.current_hash  = new_hash
                            st.session_state.index_stats   = {"docs": n_docs, "chunks": n_chunks}
                            st.session_state.messages      = []   # fresh chat for new docs
                            st.session_state.chat_history  = []   # clear memory for new docs
                            st.success(f"✓ Indexed {n_docs} doc(s), {n_chunks} chunks")
                        except Exception as e:
                            st.error(f"Indexing failed: {e}")

    # Status indicator
    st.markdown("---")
    if st.session_state.vectorstore:
        st.markdown('<span class="pill-green">● Index Ready</span>', unsafe_allow_html=True)
        stats = st.session_state.index_stats
        st.caption(f"{stats.get('docs',0)} doc(s) · {stats.get('chunks',0)} chunks")
        st.markdown("**Indexed files:**")
        for fname in st.session_state.indexed_files:
            ext = Path(fname).suffix.upper().lstrip(".")
            icon = {"PDF": "🔴", "DOCX": "🔵", "TXT": "⬜"}.get(ext, "📄")
            st.caption(f"{icon} {fname}")
    else:
        st.markdown('<span class="pill-orange">○ No Index</span>', unsafe_allow_html=True)
        st.caption("Upload documents above to begin.")

    st.markdown("---")
    st.markdown("### 📋 Chat Management")
    
    # New Chat
    if st.button("➕ New Chat", use_container_width=True):
        if st.session_state.messages:
            history.save_session(
                st.session_state.session_id,
                st.session_state.messages,
                st.session_state.chat_history
            )
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.session_state.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.rerun()

    # Chat History
    old_sessions = history.list_sessions()
    if old_sessions:
        session_labels = {s["id"]: s["label"] for s in old_sessions}
        options = ["-- Select --"] + list(session_labels.keys())
        
        def on_chat_select():
            sel = st.session_state.chat_selectbox
            if sel != "-- Select --" and sel != st.session_state.session_id:
                data = history.load_session(sel)
                if data:
                    # Reconstruct Document objects for sources
                    clean_messages = []
                    for m in data["messages"]:
                        if m.get("role") == "assistant" and m.get("sources"):
                            m["sources"] = [
                                (Document(page_content=s["page_content"], metadata=s["metadata"]), s["score"])
                                for s in m["sources"]
                            ]
                        clean_messages.append(m)
                    
                    # Reconstruct ChatTurn objects
                    clean_history = [
                        gen_module.ChatTurn(question=h["question"], answer=h["answer"])
                        for h in data["chat_history"]
                    ]
                    
                    st.session_state.messages = clean_messages
                    st.session_state.chat_history = clean_history
                    st.session_state.session_id = sel

        if "chat_selectbox" not in st.session_state:
            st.session_state.chat_selectbox = "-- Select --"
            
        if st.session_state.session_id in options:
            st.session_state.chat_selectbox = st.session_state.session_id
        else:
            st.session_state.chat_selectbox = "-- Select --"

        st.selectbox(
            "Load Previous Chat",
            options=options,
            format_func=lambda x: session_labels.get(x, x),
            key="chat_selectbox",
            on_change=on_chat_select,
            label_visibility="collapsed"
        )

    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    answer_style = st.radio("Answer Style", ["Short & Fast", "Long & Detailed"], index=0)
    verbosity = "short" if "Short" in answer_style else "long"
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, config.TOP_K)

    if st.button("🗑️ Reset Current View", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

    st.markdown("---")
    st.caption(
        f"**LLM:** {config.GEMINI_MODEL}  \n"
        f"**Embeddings:** {config.EMBEDDING_MODEL}  \n"
        f"**Chunk size:** {config.CHUNK_SIZE} · overlap {config.CHUNK_OVERLAP}"
    )

    if not keys_ok:
        st.error("⚠️ API key missing.\nAdd `GEMINI_API_KEY` to your `.env` file.")


# ── Main Panel ────────────────────────────────────────────────────────────────

# ── Header ────────────────────────────────────────────────────────────────────

st.markdown("""
<div style="
    background: linear-gradient(135deg, rgba(79, 70, 229, 0.08), rgba(124, 58, 237, 0.05));
    border: 1px solid rgba(129, 140, 248, 0.2);
    border-radius: 24px;
    padding: 32px;
    margin-bottom: 30px;
    backdrop-filter: blur(20px);
    text-align: center;
">
    <div style="font-size: 3.5rem; margin-bottom: 15px;">🧠</div>
    <h1 style="
        margin: 0; 
        font-family: 'Outfit', sans-serif;
        font-size: 2.5rem; 
        font-weight: 800;
        letter-spacing: -0.03em;
        background: linear-gradient(to right, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    ">DocMind</h1>
    <p style="color: #94a3b8; font-size: 1.1rem; margin-top: 10px; font-weight: 400;">
        Intelligent Knowledge Retrieval & Analysis
    </p>
</div>
""", unsafe_allow_html=True)

# Empty state
if not st.session_state.vectorstore and not st.session_state.messages:
    st.markdown("""
    <div style="text-align:center; padding:40px 0;">
        <h3 style="color:#f8fafc; font-weight:600; font-size:1.4rem;">Get Started</h3>
        <p style="color:#64748b; margin-bottom:40px;">Follow these steps to initialize your knowledge base.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    steps = [
        ("📤", "Upload", "Add your documents (.pdf, .txt, .docx) via the sidebar."),
        ("⚡", "Index", "Click 'Start Indexing' to process and embed your data."),
        ("💬", "Analyze", "Ask complex questions and get cited, factual answers.")
    ]
    
    for col, (icon, title, desc) in zip([col1, col2, col3], steps):
        with col:
            st.markdown(f"""
            <div style="
                background: rgba(15, 23, 42, 0.4);
                border: 1px solid rgba(129, 140, 248, 0.15);
                border-radius: 20px;
                padding: 30px 20px;
                text-align: center;
                height: 200px;
                transition: transform 0.3s ease;
            ">
                <div style="font-size: 2.5rem; margin-bottom: 15px;">{icon}</div>
                <div style="color: #f8fafc; font-weight: 700; font-size: 1.1rem; margin-bottom: 10px;">{title}</div>
                <div style="color: #64748b; font-size: 0.9rem; line-height: 1.5;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
    st.stop()

# ── Chat History ──────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("📎 Source Chunks", expanded=False):
                    for i, (doc, score) in enumerate(msg["sources"], 1):
                        m = doc.metadata
                        cols = st.columns([3, 2, 1])
                        cols[0].markdown(f"**{m.get('filename','?')}**")
                        cols[1].caption(f"Chunk {m.get('chunk_index','?')}/{m.get('total_chunks','?')}")
                        cols[2].caption(f"score `{score:.4f}`")
                        st.caption(doc.page_content[:300] + "…")
                        if i < len(msg["sources"]):
                            st.divider()

# ── Input ─────────────────────────────────────────────────────────────────────

question = st.chat_input(
    "Ask a question about your documents …",
    disabled=(not st.session_state.vectorstore or not keys_ok),
)

if question:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate & stream answer
    with st.chat_message("assistant", avatar="🤖"):
        try:
            if not keys_ok:
                st.error("API keys not configured.")
                st.stop()

            llm = _get_llm()

            # --- Visual Search Status ---
            with st.status("🔍 Searching documents...") as status:
                st.write("Performing hybrid search (semantic + keyword)...")
                chunks = ret_module.retrieve_chunks(
                    question,
                    st.session_state.vectorstore,
                    top_k,
                    bm25_index=st.session_state.bm25_index if config.HYBRID_SEARCH else None,
                    all_docs=st.session_state.all_chunks if config.HYBRID_SEARCH else None,
                )
                
                status.update(label="✍️ Generating answer...", state="running")
                
                # Setup the stream generator inside the status so we are ready
                stream_gen = gen_module.generate_answer_stream(
                    question,
                    chunks,
                    chat_history=st.session_state.chat_history,
                    llm=llm,
                    answer_length=verbosity,
                )
                status.update(label="✅ Search complete!", state="complete", expanded=False)

            # --- Thinking Indicator ---
            thinking_placeholder = st.empty()
            with thinking_placeholder:
                st.markdown("""
                <div class="thinking-container">
                    <div class="brain-icon">🧠</div>
                    <div style="font-style: italic;">DocMind is synthesizing the answer...</div>
                </div>
                """, unsafe_allow_html=True)

            # --- Streaming with typewriter effect ---
            # st.write_stream consumes the generator and returns the full text
            full_text = st.write_stream(stream_gen)
            thinking_placeholder.empty()

            # Reconstruct result from the streamed data
            if "I could not find an answer" in full_text:
                source_chunks = []
            else:
                source_chunks = chunks

            if source_chunks:
                with st.expander("📎 Source Chunks", expanded=False):
                    for i, (doc, score) in enumerate(source_chunks, 1):
                        m = doc.metadata
                        cols = st.columns([3, 2, 1])
                        cols[0].markdown(f"**{m.get('filename','?')}**")
                        cols[1].caption(f"Chunk {m.get('chunk_index','?')}/{m.get('total_chunks','?')}")
                        cols[2].caption(f"score `{score:.4f}`")
                        st.caption(doc.page_content[:300] + "…")
                        if i < len(source_chunks):
                            st.divider()

            # Save to chat messages (for display on rerun)
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_text,
                "sources": source_chunks,
            })

            # Save to conversational memory (for next question)
            st.session_state.chat_history.append(
                gen_module.ChatTurn(question=question, answer=full_text)
            )
            # Keep history to last 10 turns to avoid huge prompts
            if len(st.session_state.chat_history) > 10:
                st.session_state.chat_history = st.session_state.chat_history[-10:]

            # Auto-save current session
            history.save_session(
                st.session_state.session_id,
                st.session_state.messages,
                st.session_state.chat_history
            )

        except Exception as e:
            st.error(f"Error: {e}")
