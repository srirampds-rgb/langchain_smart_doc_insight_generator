import streamlit as st
import tempfile
import os
import re
from dotenv import load_dotenv

load_dotenv()


from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import shutil
from self_rag import build_self_rag_graph

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Personal Knowledge Explorer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Dark gradient background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        color: #e0e0e0;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(255,255,255,0.05);
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    /* Title */
    .hero-title {
        font-size: 2.6rem;
        font-weight: 700;
        background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .hero-sub {
        font-size: 1rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
    }

    /* Cards */
    .chunk-card {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(8px);
        transition: border-color 0.25s ease;
    }
    .chunk-card:hover {
        border-color: rgba(167,139,250,0.5);
    }

    /* Score badge */
    .score-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        color: #fff;
    }
    .score-high   { background: linear-gradient(90deg,#34d399,#059669); }
    .score-medium { background: linear-gradient(90deg,#fbbf24,#d97706); }
    .score-low    { background: linear-gradient(90deg,#f87171,#dc2626); }

    /* Highlight */
    mark {
        background: rgba(167,139,250,0.35);
        color: #e0e0e0;
        border-radius: 3px;
        padding: 0 2px;
    }

    /* Metric boxes */
    .metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; }
    .metric-box {
        flex: 1;
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .metric-box .val {
        font-size: 2rem; font-weight: 700;
        background: linear-gradient(90deg,#a78bfa,#60a5fa);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .metric-box .lbl { font-size: 0.78rem; color:#94a3b8; margin-top:2px; }

    /* File tags */
    .file-tag {
        display: inline-block;
        background: rgba(96,165,250,0.15);
        border: 1px solid rgba(96,165,250,0.3);
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 0.78rem;
        color: #93c5fd;
        margin: 3px 3px 3px 0;
    }

    /* Divider */
    hr { border-color: rgba(255,255,255,0.08); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Helper utilities
# ─────────────────────────────────────────────
CHROMA_PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "knowledge_explorer"

@st.cache_resource(show_spinner="Loading embedding model…")
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )

def build_vectorstore(chunks: list[str], embeddings, persist: bool = False) -> Chroma:
    """Create a fresh Chroma collection from text chunks."""
    kwargs = {"collection_name": COLLECTION_NAME}
    if persist:
        # Wipe old collection so we start clean
        if os.path.isdir(CHROMA_PERSIST_DIR):
            shutil.rmtree(CHROMA_PERSIST_DIR)
        kwargs["persist_directory"] = CHROMA_PERSIST_DIR
    return Chroma.from_texts(chunks, embeddings, **kwargs)

def highlight_keywords(text: str, query: str) -> str:
    """Wrap query keywords in <mark> tags for highlighting."""
    words = [w.strip() for w in re.split(r"\s+", query) if len(w.strip()) > 2]
    for word in words:
        text = re.sub(
            rf"(?i)({re.escape(word)})",
            r"<mark>\1</mark>",
            text,
        )
    return text

def score_class(distance: float) -> str:
    """Return CSS class based on Chroma cosine distance (lower = better, 0–2 range)."""
    if distance < 0.35:
        return "score-high"
    elif distance < 0.70:
        return "score-medium"
    return "score-low"

def score_label(distance: float) -> str:
    if distance < 0.35:
        return "High relevance"
    elif distance < 0.70:
        return "Medium relevance"
    return "Low relevance"

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    top_k = st.slider("Top-K results", min_value=1, max_value=10, value=3)
    chunk_size = st.slider("Chunk size (chars)", min_value=300, max_value=2000, value=1000, step=100)
    chunk_overlap = st.slider("Chunk overlap (chars)", min_value=0, max_value=400, value=20, step=20)

    st.divider()
    save_index = st.checkbox("💾 Persist ChromaDB to disk", value=False)
    load_saved = st.checkbox("📂 Load previously saved ChromaDB", value=False)

    st.divider()
    use_self_rag = st.checkbox("🤖 Enable Self-RAG (AI Generation)", value=False)
    
    # Check for API key in .env or show fallback input
    env_api_key = os.getenv("OPENAI_API_KEY")
    openai_api_key = env_api_key if env_api_key else ""
    
    if use_self_rag:
        if not openai_api_key or openai_api_key == "your-api-key-here":
            openai_api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
            if not openai_api_key:
                st.warning("Please enter your OpenAI API key to use Self-RAG, or set it in the .env file.")
        else:
            st.success("✅ OpenAI API Key loaded from .env")

    st.divider()
    st.markdown(
        """
        <div style='font-size:0.8rem;color:#64748b;'>
        🔹 No LLM used — pure semantic search<br>
        🔹 Powered by MiniLM + ChromaDB<br>
        🔹 All processing is local
        </div>
        """,
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
# Hero Header
# ─────────────────────────────────────────────
st.markdown('<div class="hero-title">🧠 Personal Knowledge Explorer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Upload your PDFs → build a semantic search engine over your own knowledge</div>',
    unsafe_allow_html=True,
)
st.divider()

# ─────────────────────────────────────────────
# Embeddings (cached)
# ─────────────────────────────────────────────
embeddings = load_embeddings()

# ─────────────────────────────────────────────
# Load saved index path
# ─────────────────────────────────────────────
vectorstore = None
total_chunks = 0
all_file_names: list[str] = []

if load_saved and os.path.isdir(CHROMA_PERSIST_DIR):
    with st.spinner("Loading saved ChromaDB from disk…"):
        try:
            vectorstore = Chroma(
                persist_directory=CHROMA_PERSIST_DIR,
                embedding_function=embeddings,
                collection_name=COLLECTION_NAME,
            )
        except Exception as e:
            st.error(f"Failed to load saved ChromaDB: {e}")
    if vectorstore:
        st.success("✅ Loaded saved ChromaDB from disk.")

# ─────────────────────────────────────────────
# File Upload (multi-file)
# ─────────────────────────────────────────────
st.markdown("### 📁 Upload Documents")
uploaded_files = st.file_uploader(
    "Upload one or more PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    help="You can upload multiple PDFs — all will be merged into one searchable knowledge base.",
)

if uploaded_files:
    all_chunks: list[str] = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    progress = st.progress(0, text="Processing files…")
    for idx, uploaded_file in enumerate(uploaded_files):
        all_file_names.append(uploaded_file.name)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        full_text = " ".join(doc.page_content for doc in documents)
        chunks = splitter.split_text(full_text)
        all_chunks.extend(chunks)
        os.unlink(tmp_path)
        progress.progress((idx + 1) / len(uploaded_files), text=f"Processed: {uploaded_file.name}")

    progress.empty()
    total_chunks = len(all_chunks)

    with st.spinner("Building ChromaDB vector store…"):
        vectorstore = build_vectorstore(all_chunks, embeddings, persist=save_index)

    if save_index:
        st.toast("💾 ChromaDB persisted to disk!", icon="✅")

    # --- Metrics row ---
    st.markdown(
        f"""
        <div class="metric-row">
          <div class="metric-box"><div class="val">{len(uploaded_files)}</div><div class="lbl">Files uploaded</div></div>
          <div class="metric-box"><div class="val">{total_chunks}</div><div class="lbl">Chunks created</div></div>
          <div class="metric-box"><div class="val">{chunk_size}</div><div class="lbl">Chunk size</div></div>
          <div class="metric-box"><div class="val">{chunk_overlap}</div><div class="lbl">Overlap</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- File tags ---
    tags_html = " ".join(f'<span class="file-tag">📄 {n}</span>' for n in all_file_names)
    st.markdown(tags_html, unsafe_allow_html=True)
    st.markdown("")

# ─────────────────────────────────────────────
# Query Interface
# ─────────────────────────────────────────────
st.divider()
st.markdown("### 🔍 Search Your Knowledge Base")

if vectorstore is None:
    st.info("⬆️  Upload at least one PDF (or load a saved index) to start searching.")
else:
    query = st.text_input(
        "Ask a question or enter keywords:",
        placeholder="e.g. What are my key skills?  /  Explain investment strategy",
    )

    if query:
        if not use_self_rag or not openai_api_key:
            retriever_results = vectorstore.similarity_search_with_score(query, k=top_k)

            if not retriever_results:
                st.warning("No results found. Try a different query.")
            else:
                st.markdown(f"#### 📌 Top {len(retriever_results)} Relevant Sections")
                for i, (doc, distance) in enumerate(retriever_results):
                    css_cls = score_class(distance)
                    lbl = score_label(distance)
                    highlighted = highlight_keywords(doc.page_content, query)

                    st.markdown(
                        f'''
                        <div class="chunk-card">
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.6rem;">
                                <strong style="color:#c4b5fd;">Chunk {i+1}</strong>
                                <span class="score-badge {css_cls}">{lbl} &nbsp;| dist: {distance:.4f}</span>
                            </div>
                            <div style="font-size:0.92rem;line-height:1.65;color:#cbd5e1;">{highlighted}</div>
                        </div>
                        ''',
                        unsafe_allow_html=True,
                    )
        else:
            final_generation = ""
            final_docs = []
            
            with st.status("🤖 Running Self-RAG Pipeline...", expanded=True) as status:
                st.write("Initializing Self-RAG State Graph...")
                graph = build_self_rag_graph(api_key=openai_api_key, vectorstore=vectorstore, k=top_k)
                
                state = {
                    "question": query,
                    "messages": []
                }
                
                try:
                    # langgraph limits iterations to default 25 to prevent infinite loops
                    for event in graph.stream(state):
                        for node, state_update in event.items():
                            if "messages" in state_update and state_update["messages"]:
                                latest_msg = state_update["messages"][-1]
                                st.write(f"✓ **{latest_msg['step']}**: {latest_msg['info']}")
                                
                            if "generation" in state_update:
                                final_generation = state_update["generation"]
                            if "filtered_documents" in state_update:
                                final_docs = state_update["filtered_documents"]
                                
                    status.update(label="Self-RAG Pipeline Complete!", state="complete", expanded=False)
                except Exception as e:
                    status.update(label="Self-RAG Pipeline failed.", state="error")
                    st.error(f"Error running pipeline: {e}")
            
            if final_generation:
                st.markdown("### 💡 AI Generated Answer")
                st.info(final_generation)
                
                if final_docs:
                    with st.expander(f"📌 View {len(final_docs)} Verified Source chunks"):
                        for i, doc in enumerate(final_docs):
                            highlighted = highlight_keywords(doc.page_content, query)
                            st.markdown(
                                f'''
                                <div class="chunk-card">
                                    <strong style="color:#c4b5fd;">Source {i+1}</strong>
                                    <div style="font-size:0.92rem;line-height:1.65;color:#cbd5e1;margin-top:8px;">{highlighted}</div>
                                </div>
                                ''',
                                unsafe_allow_html=True,
                            )

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.divider()
st.markdown(
    "<div style='text-align:center;font-size:0.78rem;color:#475569;'>"
    "Personal Knowledge Explorer · Semantic Search · No LLM · Powered by MiniLM + ChromaDB"
    "</div>",
    unsafe_allow_html=True,
)
