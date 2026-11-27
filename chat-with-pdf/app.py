import importlib
import os
import streamlit as st
import rag

importlib.reload(rag)
from rag import (
    GOOGLE_API_KEY,
    TOP_K,
    load_pdf_from_bytes,
    split_text_chunks,
    get_embedding_model,
    build_faiss_index,
    retrieve_context,
    create_lcel_chain,
    stream_rag_response,
)

# ----------------- PAGE CONFIGURATION & METADATA -----------------
st.set_page_config(
    page_title="AskMyDocs — Fast RAG Intelligence",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ----------------- ADVANCED MONOCHROME GRADIENT CSS -----------------
st.markdown("""
<style>
    /* 1. Eliminate Streamlit default header bar & decoration strip */
    header[data-testid="stHeader"], header, [data-testid="stHeader"] {
        background: transparent !important;
        background-color: transparent !important;
    }
    div[data-testid="stDecoration"] {
        display: none !important;
    }
    
    /* 2. Global unified seamless background across all viewport containers */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stAppViewBlockContainer"], .stApp, .main {
        background: radial-gradient(circle at 50% 0%, #15151b 0%, #0c0c0f 55%, #060608 100%) fixed !important;
        background-color: #0c0c0f !important;
        color: #f4f4f5 !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }

    /* 3. Smooth page padding */
    .block-container {
        padding-top: 2.2rem !important;
        padding-bottom: 3rem !important;
    }
    
    /* Remove sidebar completely */
    [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }

    /* Hero title with silver metallic gradient */
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.12);
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 500;
        color: #d4d4d8;
        margin-bottom: 12px;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    .hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(180deg, #FFFFFF 0%, #E4E4E7 50%, #71717A 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -1px;
        margin-bottom: 6px;
    }
    .hero-sub {
        color: #a1a1aa;
        font-size: 0.95rem;
        line-height: 1.5;
        margin-bottom: 24px;
    }

    /* Document intelligence card */
    .doc-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 14px;
        padding: 16px 20px;
        margin-bottom: 18px;
        display: flex;
        flex-direction: column;
        gap: 10px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    .doc-meta-row {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
    }
    .doc-title {
        font-weight: 600;
        font-size: 1rem;
        color: #ffffff;
    }
    .doc-pill {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.14);
        padding: 3px 10px;
        border-radius: 6px;
        font-size: 0.75rem;
        color: #e4e4e7;
    }
    .status-dot {
        width: 8px;
        height: 8px;
        background: #10b981;
        border-radius: 50%;
        display: inline-block;
        box-shadow: 0 0 8px #10b981;
    }

    /* Custom File Uploader */
    div[data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.02) !important;
        border: 1px dashed rgba(255, 255, 255, 0.2) !important;
        border-radius: 14px !important;
        padding: 12px !important;
        transition: all 0.2s ease-in-out;
    }
    div[data-testid="stFileUploader"]:hover {
        border-color: rgba(255, 255, 255, 0.45) !important;
        background: rgba(255, 255, 255, 0.04) !important;
    }

    /* Chat message aesthetic */
    div[data-testid="stChatMessage"] {
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 16px 20px;
        margin-bottom: 12px;
        background: rgba(255, 255, 255, 0.02);
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.2);
    }
    
    /* Expandable sources */
    .stExpander {
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 10px !important;
        background: rgba(255, 255, 255, 0.015) !important;
        margin-top: 10px;
    }

    /* Quick question prompt buttons */
    .quick-prompts {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- PRE-LOAD EMBEDDING ENGINE (INSTANT WARMUP) -----------------
@st.cache_resource(show_spinner=False)
def get_cached_embedder():
    """Warms up local sentence-transformers model once into memory."""
    return get_embedding_model()

# Warm up embedder in memory on load
embedder = get_cached_embedder()

# ----------------- UI HEADER -----------------
st.markdown('<div class="hero-badge"><span class="status-dot"></span> Fast RAG Engine · LCEL</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">📄 AskMyDocs</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Upload any PDF to ask questions grounded strictly in your document with sub-second retrieval & real-time streaming citations.</div>',
    unsafe_allow_html=True
)

# Validate API key presence
if not GOOGLE_API_KEY or GOOGLE_API_KEY == "your_actual_gemini_api_key_here":
    st.warning("⚠️ **Gemini API Key Missing**: Please set `GOOGLE_API_KEY` in your `.env` file to activate the assistant.")
    st.stop()

# ----------------- FAST DOCUMENT PIPELINE -----------------
@st.cache_resource(show_spinner="⚡ Parsing & indexing document...")
def process_pdf_file(file_bytes: bytes):
    """In-memory extraction and vector indexing."""
    docs = load_pdf_from_bytes(file_bytes)
    chunks = split_text_chunks(docs)
    vstore = build_faiss_index(chunks, embedder)
    return vstore, len(docs), len(chunks)

# Document uploader (clean drag & drop)
uploaded_file = st.file_uploader(
    "Upload PDF Document",
    type="pdf",
    label_visibility="collapsed",
    help="Drag and drop your PDF here"
)

if not uploaded_file:
    st.info("👆 Upload any PDF document above to start asking questions.")
    st.stop()

# Run fast in-memory indexing
vector_store, num_pages, num_chunks = process_pdf_file(uploaded_file.getvalue())

# Render sleek document status card
file_size_kb = len(uploaded_file.getvalue()) / 1024
st.markdown(f"""
<div class="doc-card">
    <div class="doc-meta-row">
        <span class="status-dot"></span>
        <span class="doc-title"><b>{uploaded_file.name}</b></span>
        <span class="doc-pill">{file_size_kb:.1f} KB</span>
        <span class="doc-pill">{num_pages} Page{"s" if num_pages != 1 else ""}</span>
        <span class="doc-pill">{num_chunks} Chunks Indexed</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ----------------- CHAT SESSION STATE -----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Quick-start suggestions if conversation is empty
if len(st.session_state.messages) == 0:
    st.markdown("<small style='color: #a1a1aa;'>💡 Try asking:</small>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    preset_query = None
    if c1.button("📋 Summarize key points", use_container_width=True):
        preset_query = "Summarize the key points and conclusions of this document in 3-5 concise bullet points."
    if c2.button("🔍 Core achievements/facts", use_container_width=True):
        preset_query = "What are the most notable achievements, skills, or key facts detailed in this document?"
    if c3.button("📊 Extract dates & numbers", use_container_width=True):
        preset_query = "List all important dates, metrics, and numerical data found in the document."
else:
    preset_query = None

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📌 Document Sources"):
                for src in msg["sources"]:
                    st.markdown(f"**Page {src['page']}**: {src['text']}")

# Handle user input (from chat input or quick prompt button)
user_query = st.chat_input("Ask a question about your PDF...") or preset_query

if user_query:
    # Append & display user message
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    try:
        # Retrieve relevant chunks & build context
        context_text, sources = retrieve_context(vector_store, user_query, top_k=TOP_K)
        chain = create_lcel_chain()

        # Stream assistant response in real-time
        with st.chat_message("assistant"):
            answer = st.write_stream(stream_rag_response(chain, context_text, user_query))
            if sources:
                with st.expander("📌 Document Sources"):
                    for src in sources:
                        st.markdown(f"**Page {src['page']}**: {src['text']}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })
    except Exception as e:
        st.error(f"⚠️ Error answering question: {e}")
