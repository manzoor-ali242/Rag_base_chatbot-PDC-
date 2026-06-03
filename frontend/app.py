"""
Streamlit Frontend for the RAG Chatbot
──────────────────────────────────────
A clean, user-friendly interface for:
  • Uploading documents (PDF / TXT)
  • Asking questions about uploaded documents
  • Viewing retrieved context chunks alongside answers
"""

import streamlit as st
import requests
import time

# ─── Configuration ───────────────────────────────────────────────────
API_BASE_URL = "http://localhost:8000"

# ─── Page Config ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="📚 RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 1px solid rgba(255,255,255,0.1);
    }

    /* Header styling */
    .main-header {
        text-align: center;
        padding: 1.5rem 0;
        background: linear-gradient(135deg, rgba(102,126,234,0.15), rgba(118,75,162,0.15));
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.1);
        backdrop-filter: blur(10px);
        margin-bottom: 2rem;
    }
    .main-header h1 {
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        color: #a0a0b8;
        font-size: 1.1rem;
    }

    /* Context card */
    .context-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        transition: transform 0.2s, border-color 0.2s;
    }
    .context-card:hover {
        transform: translateY(-2px);
        border-color: rgba(102,126,234,0.5);
    }
    .context-card .source-tag {
        display: inline-block;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        font-size: 0.75rem;
        padding: 2px 10px;
        border-radius: 20px;
        margin-bottom: 0.5rem;
        font-weight: 600;
    }
    .context-card .chunk-text {
        color: #c0c0d0;
        font-size: 0.9rem;
        line-height: 1.6;
    }
    .context-card .score-badge {
        color: #667eea;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* Answer card */
    .answer-card {
        background: linear-gradient(135deg, rgba(102,126,234,0.1), rgba(118,75,162,0.1));
        border: 1px solid rgba(102,126,234,0.3);
        border-radius: 16px;
        padding: 1.5rem;
        margin-top: 1rem;
    }
    .answer-card h4 {
        color: #667eea;
        margin-bottom: 0.8rem;
    }
    .answer-card p {
        color: #e0e0f0;
        line-height: 1.8;
    }

    /* Stats card */
    .stat-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .stat-card h3 {
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 1.8rem;
        margin: 0;
    }
    .stat-card p {
        color: #a0a0b8;
        font-size: 0.85rem;
        margin: 0;
    }

    /* Upload success */
    .upload-success {
        background: rgba(76,175,80,0.1);
        border: 1px solid rgba(76,175,80,0.3);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #81c784;
    }

    /* Divider */
    hr {
        border-color: rgba(255,255,255,0.1);
    }
</style>
""", unsafe_allow_html=True)


# ─── Helper Functions ────────────────────────────────────────────────

def check_api_health() -> dict | None:
    """Check if the FastAPI backend is running."""
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return r.json()
    except requests.exceptions.ConnectionError:
        return None


def upload_file(uploaded_file) -> dict | None:
    """Upload a file to the backend API."""
    try:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        r = requests.post(f"{API_BASE_URL}/upload", files=files, timeout=120)
        if r.status_code == 200:
            return r.json()
        else:
            st.error(f"Upload failed: {r.json().get('detail', 'Unknown error')}")
            return None
    except Exception as e:
        st.error(f"Connection error: {e}")
        return None


def query_chatbot(question: str) -> dict | None:
    """Send a question to the RAG pipeline."""
    try:
        r = requests.post(
            f"{API_BASE_URL}/query",
            json={"question": question},
            timeout=60,
        )
        if r.status_code == 200:
            return r.json()
        else:
            st.error(f"Query failed: {r.json().get('detail', 'Unknown error')}")
            return None
    except Exception as e:
        st.error(f"Connection error: {e}")
        return None


def get_documents() -> dict | None:
    """Fetch the list of uploaded documents."""
    try:
        r = requests.get(f"{API_BASE_URL}/documents", timeout=5)
        return r.json()
    except Exception:
        return None


def clear_all() -> bool:
    """Clear all uploaded documents and embeddings."""
    try:
        r = requests.post(f"{API_BASE_URL}/clear", timeout=10)
        return r.status_code == 200
    except Exception:
        return False


# ─── Initialise Session State ────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ─── Sidebar ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📁 Document Manager")
    st.markdown("---")

    # Health check
    health = check_api_health()
    if health:
        st.success("✅ Backend API is running")

        # Stats
        cols = st.columns(2)
        with cols[0]:
            st.markdown(
                f"""<div class="stat-card">
                    <h3>{health.get('documents_indexed', 0)}</h3>
                    <p>Chunks Indexed</p>
                </div>""",
                unsafe_allow_html=True,
            )

        docs_info = get_documents()
        with cols[1]:
            doc_count = len(docs_info["documents"]) if docs_info else 0
            st.markdown(
                f"""<div class="stat-card">
                    <h3>{doc_count}</h3>
                    <p>Documents</p>
                </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # File Upload
        st.markdown("### 📤 Upload Document")
        uploaded_file = st.file_uploader(
            "Choose a PDF or TXT file",
            type=["pdf", "txt"],
            help="Upload a document to add it to the knowledge base.",
        )

        if uploaded_file:
            if st.button("🚀 Process Document", use_container_width=True):
                with st.spinner("Processing document..."):
                    result = upload_file(uploaded_file)
                if result:
                    st.markdown(
                        f"""<div class="upload-success">
                            ✅ <strong>{result['filename']}</strong><br>
                            📊 {result['chunks_created']} chunks created
                        </div>""",
                        unsafe_allow_html=True,
                    )
                    time.sleep(1)
                    st.rerun()

        st.markdown("---")

        # Document list
        st.markdown("### 📄 Uploaded Documents")
        if docs_info and docs_info["documents"]:
            for doc in docs_info["documents"]:
                st.markdown(f"  📎 `{doc}`")
        else:
            st.info("No documents uploaded yet.")

        st.markdown("---")

        # Clear button
        if st.button("🗑️ Clear All Data", use_container_width=True, type="secondary"):
            if clear_all():
                st.session_state.chat_history = []
                st.success("All data cleared!")
                time.sleep(1)
                st.rerun()

    else:
        st.error("❌ Backend API is offline")
        st.markdown(
            """
            **Start the backend with:**
            ```
            uvicorn backend.main:app --reload
            ```
            """
        )

# ─── Main Content Area ──────────────────────────────────────────────

# Header
st.markdown(
    """
    <div class="main-header">
        <h1>🤖 RAG Chatbot</h1>
        <p>Upload documents and ask questions — answers are grounded in your data</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Chat input
question = st.chat_input("Ask a question about your documents...")

if question:
    # Add user message to history
    st.session_state.chat_history.append({"role": "user", "content": question})

    # Get response
    with st.spinner("🔍 Searching documents and generating answer..."):
        result = query_chatbot(question)

    if result:
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": result["answer"],
            "context": result["context"],
        })

# Display chat history
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="👤"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            # Show retrieved context first
            context = msg.get("context", [])
            if context:
                with st.expander(f"📚 Retrieved Context ({len(context)} chunks)", expanded=False):
                    for i, chunk in enumerate(context, 1):
                        st.markdown(
                            f"""<div class="context-card">
                                <span class="source-tag">📎 {chunk['source']}</span>
                                <span class="score-badge"> | Distance: {chunk['score']:.4f}</span>
                                <p class="chunk-text">{chunk['chunk'][:500]}{'...' if len(chunk['chunk']) > 500 else ''}</p>
                            </div>""",
                            unsafe_allow_html=True,
                        )

            # Show the answer
            st.markdown(
                f"""<div class="answer-card">
                    <h4>💡 Answer</h4>
                    <p>{msg['content']}</p>
                </div>""",
                unsafe_allow_html=True,
            )

# Empty state
if not st.session_state.chat_history:
    st.markdown("---")
    cols = st.columns(3)
    with cols[0]:
        st.markdown(
            """
            ### 📤 Step 1: Upload
            Upload PDF or TXT documents using the sidebar.
            Your documents will be chunked and indexed.
            """
        )
    with cols[1]:
        st.markdown(
            """
            ### 💬 Step 2: Ask
            Type your question in the chat box below.
            The system will search for relevant information.
            """
        )
    with cols[2]:
        st.markdown(
            """
            ### 🎯 Step 3: Get Answers
            Receive AI-generated answers grounded in your
            documents, with source context shown.
            """
        )
