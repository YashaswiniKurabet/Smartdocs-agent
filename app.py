"""SmartDocs Agent 2.0 – Agentic AI Company Knowledge Assistant."""

import uuid

import streamlit as st
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from agent.graph import build_smartdocs_graph, create_checkpointer
from services.document_loader import load_uploaded_files, split_documents
from services.embeddings import get_embeddings
from services.vector_store import create_vector_store
from utils.helpers import (
    get_available_groq_models,
    get_groq_api_key,
    get_groq_model_name,
    safe_error_message,
    validate_query,
)
from utils.logging_config import logger

st.set_page_config(
    page_title="SmartDocs Agent 2.0 – Agentic Knowledge Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Custom CSS for Modern UI ----------
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d4ed8 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(148, 163, 184, 0.2);
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.18);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #cbd5e1;
        margin: 0 0 0.85rem 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .tech-badge {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #e2e8f0;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .metric-card {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 0.85rem 1rem;
        text-align: left;
    }
    .metric-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.72;
        margin-bottom: 0.2rem;
    }
    .metric-value {
        font-size: 1.2rem;
        font-weight: 700;
    }
    .source-card {
        background: rgba(148, 163, 184, 0.07);
        border-left: 3px solid #3b82f6;
        padding: 0.65rem 0.9rem;
        border-radius: 6px;
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">📚 SmartDocs Agent 2.0</div>
        <div class="hero-subtitle">
            Agentic AI Company Knowledge Assistant powered by LangGraph, FAISS &amp; Groq
        </div>
        <div class="badge-row">
            <span class="tech-badge">LangGraph StateGraph</span>
            <span class="tech-badge">Agent Tools</span>
            <span class="tech-badge">Conversation Memory</span>
            <span class="tech-badge">Answer Validation</span>
            <span class="tech-badge">FAISS + MiniLM</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading embedding model...")
def load_cached_embeddings():
    """Load and cache the SentenceTransformer embedding model."""
    return get_embeddings()


@st.cache_data(ttl=300, show_spinner=False)
def load_cached_models(api_key: str) -> list[str]:
    """Fetch and cache available Groq chat models for 5 minutes."""
    return get_available_groq_models(api_key)


def init_session_state():
    """Initialize Streamlit session state for conversation memory and indexing."""
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "checkpointer" not in st.session_state:
        st.session_state.checkpointer = create_checkpointer()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "indexed_files_key" not in st.session_state:
        st.session_state.indexed_files_key = None
    if "doc_stats" not in st.session_state:
        st.session_state.doc_stats = {"files": 0, "chunks": 0}
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def reset_conversation():
    """Start a fresh conversation thread without mixing previous context."""
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat_history = []
    st.session_state.pending_prompt = None
    logger.info("Started new conversation thread: %s", st.session_state.thread_id)


init_session_state()

# ---------- API Key Check ----------
GROQ_API_KEY = get_groq_api_key()
if not GROQ_API_KEY:
    st.error(
        "⚠️ No `GROQ_API_KEY` found. Please set it in `.env` (local) "
        "or Streamlit Secrets (cloud)."
    )
    st.stop()

available_models = load_cached_models(GROQ_API_KEY)
default_model = get_groq_model_name(api_key=GROQ_API_KEY)
default_idx = available_models.index(default_model) if default_model in available_models else 0

# ---------- Sidebar Controls ----------
with st.sidebar:
    st.header("⚙️ Agent Controls")
    st.success("Groq API Connected", icon="✅")

    selected_model = st.selectbox(
        "Groq LLM Model",
        options=available_models,
        index=default_idx,
        help="Automatically populated from your Groq account's active chat models.",
    )
    temperature = st.slider("Answer creativity (temperature)", 0.0, 1.0, 0.2, 0.05)
    top_k = st.slider("Search depth (chunks)", 2, 10, 4)

    st.markdown("---")
    if st.button("🔄 New Conversation", use_container_width=True, type="primary"):
        reset_conversation()
        st.rerun()

    st.caption(f"Thread ID: `{st.session_state.thread_id[:8]}`")

    st.markdown("---")
    st.markdown("**🧠 LangGraph Pipeline**")
    st.caption(
        "1. `classify_question` (intent + follow-up rewrite)\n"
        "2. `retrieve_documents` (FAISS semantic search)\n"
        "3. `tool_node` (search / summarize / keywords)\n"
        "4. `generate_answer` (grounded Groq LLM)\n"
        "5. `validate_answer` (fact check + retry/fallback)"
    )

# ---------- Document Upload & Indexing ----------
with st.expander(
    "📁 Upload & Index Company Documents (PDF, TXT, DOCX)",
    expanded=st.session_state.vector_store is None,
):
    uploaded_files = st.file_uploader(
        "Drag and drop files here or browse",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        files_signature = tuple((f.name, f.size) for f in uploaded_files)
        if st.session_state.indexed_files_key != files_signature:
            with st.spinner("🧠 Extracting text, chunking, and building FAISS index..."):
                docs, file_errors = load_uploaded_files(uploaded_files)
                for err in file_errors:
                    st.warning(f"⚠️ {err}")

                if docs:
                    chunks = split_documents(docs, chunk_size=1000, chunk_overlap=200)
                    embeddings = load_cached_embeddings()
                    st.session_state.vector_store = create_vector_store(chunks, embeddings)
                    st.session_state.indexed_files_key = files_signature
                    st.session_state.doc_stats = {
                        "files": len(uploaded_files) - len(file_errors),
                        "chunks": len(chunks),
                    }
                    st.success(
                        f"Knowledge Base Ready! Indexed **{len(chunks)}** chunk(s) "
                        f"from **{st.session_state.doc_stats['files']}** file(s)."
                    )
                else:
                    st.session_state.vector_store = None
                    st.session_state.doc_stats = {"files": 0, "chunks": 0}
                    st.error("⚠️ Could not extract content from the uploaded files.")
        elif st.session_state.vector_store is not None:
            st.success(
                f"Knowledge Base Active ({st.session_state.doc_stats['files']} file(s), "
                f"{st.session_state.doc_stats['chunks']} chunk(s))."
            )

# ---------- Status KPI Row ----------
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Documents</div>'
        f'<div class="metric-value">{st.session_state.doc_stats["files"]}</div></div>',
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">FAISS Chunks</div>'
        f'<div class="metric-value">{st.session_state.doc_stats["chunks"]}</div></div>',
        unsafe_allow_html=True,
    )
with col3:
    short_model = selected_model.split("/")[-1]
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Active Model</div>'
        f'<div class="metric-value">{short_model}</div></div>',
        unsafe_allow_html=True,
    )
with col4:
    turns = sum(1 for m in st.session_state.chat_history if m["role"] == "user")
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Turns in Thread</div>'
        f'<div class="metric-value">{turns}</div></div>',
        unsafe_allow_html=True,
    )

# ---------- Quick Action Chips ----------
if st.session_state.vector_store is not None:
    st.markdown("")
    qcol1, qcol2, qcol3 = st.columns(3)
    with qcol1:
        if st.button("📋 Summarize Documents", use_container_width=True):
            st.session_state.pending_prompt = "Summarize the uploaded documents."
    with qcol2:
        if st.button("🔑 Extract Key Topics", use_container_width=True):
            st.session_state.pending_prompt = "Extract the key topics and keywords from the uploaded documents."
    with qcol3:
        if st.button("🔍 Search Key Policies", use_container_width=True):
            st.session_state.pending_prompt = "Search the documents for the main rules and policies."

# ---------- Conversation History Display ----------
st.subheader("💬 Knowledge Assistant Chat")

if not st.session_state.chat_history:
    st.info(
        "Upload your company documents above and ask a question below. "
        "Follow-up questions automatically remember earlier turns in this conversation."
    )


def render_agent_meta(meta: dict):
    """Render LangGraph execution trace, tool selection, and source cards."""
    with st.expander("🔍 Agent Workflow, Tool & Sources"):
        m1, m2, m3 = st.columns(3)
        m1.markdown(f"**Intent:** `{meta.get('question_type', 'unknown')}`")
        m2.markdown(f"**Tool Used:** `{meta.get('selected_tool', 'none')}`")
        status = meta.get("validation_status", "unknown")
        badge = "✅ supported" if status == "supported" else f"⚠️ {status}"
        m3.markdown(f"**Validation:** `{badge}`")

        trace = meta.get("trace", [])
        if trace:
            st.markdown(f"**Execution Path:** `{' → '.join(trace)}`")

        sources = meta.get("sources", [])
        if sources:
            st.markdown("**📄 Retrieved Sources**")
            for idx, src in enumerate(sources, 1):
                snippet = src["content"][:280].replace("\n", " ")
                st.markdown(
                    f'<div class="source-card"><strong>{idx}. {src["source"]}</strong><br/>'
                    f'<small>{snippet}...</small></div>',
                    unsafe_allow_html=True,
                )


for entry in st.session_state.chat_history:
    avatar = "🧑" if entry["role"] == "user" else "🤖"
    with st.chat_message(entry["role"], avatar=avatar):
        st.markdown(entry["content"])
        if entry["role"] == "assistant" and entry.get("meta"):
            render_agent_meta(entry["meta"])

# ---------- Question Input & LangGraph Execution ----------
chat_input_val = st.chat_input("Ask a question, request a summary, or extract keywords...")
active_query = chat_input_val if chat_input_val is not None else st.session_state.pending_prompt
st.session_state.pending_prompt = None

if active_query is not None:
    is_valid, cleaned_or_err = validate_query(active_query)
    if not is_valid:
        st.warning(f"⚠️ {cleaned_or_err}")
    elif st.session_state.vector_store is None:
        st.error("⚠️ Please upload and index at least one document first.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": cleaned_or_err})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(cleaned_or_err)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🤖 Running LangGraph agent workflow..."):
                try:
                    llm = ChatGroq(
                        groq_api_key=GROQ_API_KEY,
                        model_name=selected_model,
                        temperature=temperature,
                    )
                    graph = build_smartdocs_graph(
                        llm=llm,
                        vector_store=st.session_state.vector_store,
                        top_k=top_k,
                        checkpointer=st.session_state.checkpointer,
                    )
                    config = {"configurable": {"thread_id": st.session_state.thread_id}}
                    result = graph.invoke(
                        {
                            "messages": [HumanMessage(content=cleaned_or_err)],
                            "question": cleaned_or_err,
                        },
                        config=config,
                    )

                    answer = result.get("answer", "No answer generated.")
                    meta = {
                        "question_type": result.get("question_type", "general_qa"),
                        "selected_tool": result.get("selected_tool", "none"),
                        "validation_status": result.get("validation_status", "unknown"),
                        "trace": result.get("trace", []),
                        "sources": result.get("retrieved_docs", []),
                    }

                    st.markdown(answer)
                    render_agent_meta(meta)

                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": answer, "meta": meta}
                    )
                except Exception as exc:
                    err_msg = safe_error_message(exc)
                    st.error(f"❌ {err_msg}")
