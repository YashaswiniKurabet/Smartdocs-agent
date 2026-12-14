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
    get_groq_api_key,
    get_groq_model_name,
    safe_error_message,
    validate_query,
)
from utils.logging_config import logger

st.set_page_config(
    page_title="SmartDocs Agent 2.0 – KnowledgeBase AI",
    page_icon="📚",
    layout="wide",
)

st.title("📚 SmartDocs Agent 2.0 – Agentic AI Company Knowledge Assistant")
st.markdown(
    "Upload company documents (PDF, TXT, DOCX) and ask questions, request summaries, "
    "or extract key topics. Follow-up questions automatically use conversation memory."
)


@st.cache_resource(show_spinner="Loading embedding model...")
def load_cached_embeddings():
    """Load and cache the SentenceTransformer embedding model."""
    return get_embeddings()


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


def reset_conversation():
    """Start a fresh conversation thread without mixing previous context."""
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat_history = []
    logger.info("Started new conversation thread: %s", st.session_state.thread_id)


init_session_state()

# ---------- Sidebar Controls ----------
st.sidebar.header("⚙️ Settings")
temperature = st.sidebar.slider("Answer creativity (temperature)", 0.0, 1.0, 0.2)
top_k = st.sidebar.slider("Search depth (chunks)", 2, 10, 4)

if st.sidebar.button("🔄 New Conversation", use_container_width=True):
    reset_conversation()
    st.rerun()

st.sidebar.caption(f"Conversation ID: `{st.session_state.thread_id[:8]}`")

# ---------- API Key Check ----------
GROQ_API_KEY = get_groq_api_key()
if not GROQ_API_KEY:
    st.error(
        "⚠️ No `GROQ_API_KEY` found. Please set it in `.env` (local) "
        "or Streamlit Secrets (cloud)."
    )
    st.stop()

# ---------- Document Upload & Indexing ----------
uploaded_files = st.file_uploader(
    "📁 Upload PDF, TXT, or DOCX company documents",
    type=["pdf", "txt", "docx"],
    accept_multiple_files=True,
)

if uploaded_files:
    files_signature = tuple((f.name, f.size) for f in uploaded_files)
    if st.session_state.indexed_files_key != files_signature:
        with st.spinner("🧠 Processing and indexing your documents..."):
            docs, file_errors = load_uploaded_files(uploaded_files)
            for err in file_errors:
                st.warning(f"⚠️ {err}")

            if docs:
                chunks = split_documents(docs, chunk_size=1000, chunk_overlap=200)
                embeddings = load_cached_embeddings()
                st.session_state.vector_store = create_vector_store(chunks, embeddings)
                st.session_state.indexed_files_key = files_signature
                st.success(f"📚 Knowledge Base Ready! Indexed {len(chunks)} chunk(s) from {len(docs)} section(s).")
            else:
                st.session_state.vector_store = None
                st.error("⚠️ Could not extract content from the uploaded files.")
    elif st.session_state.vector_store is not None:
        st.success("📚 Knowledge Base Ready!")

# ---------- Conversation History Display ----------
st.subheader("💬 Ask a Question")

for entry in st.session_state.chat_history:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry["role"] == "assistant" and entry.get("meta"):
            meta = entry["meta"]
            with st.expander("🔍 Agent Workflow, Tool & Sources"):
                st.markdown(
                    f"- **Intent:** `{meta.get('question_type', 'unknown')}`\n"
                    f"- **Tool Used:** `{meta.get('selected_tool', 'none')}`\n"
                    f"- **Validation:** `{meta.get('validation_status', 'unknown')}`\n"
                    f"- **Nodes Executed:** `{' → '.join(meta.get('trace', []))}`"
                )
                sources = meta.get("sources", [])
                if sources:
                    st.markdown("**📄 Sources**")
                    for idx, src in enumerate(sources, 1):
                        st.markdown(f"**{idx}. {src['source']}**")
                        st.caption(src["content"][:250] + "...")

# ---------- Question Input & LangGraph Execution ----------
user_query = st.chat_input("Ask a question, request a summary, or extract keywords...")

if user_query is not None:
    is_valid, cleaned_or_err = validate_query(user_query)
    if not is_valid:
        st.warning(f"⚠️ {cleaned_or_err}")
    elif st.session_state.vector_store is None:
        st.error("⚠️ Please upload and index at least one document first.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": cleaned_or_err})
        with st.chat_message("user"):
            st.markdown(cleaned_or_err)

        with st.chat_message("assistant"):
            with st.spinner("🤖 Running LangGraph agent workflow..."):
                try:
                    llm = ChatGroq(
                        groq_api_key=GROQ_API_KEY,
                        model_name=get_groq_model_name(),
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
                    with st.expander("🔍 Agent Workflow, Tool & Sources"):
                        st.markdown(
                            f"- **Intent:** `{meta['question_type']}`\n"
                            f"- **Tool Used:** `{meta['selected_tool']}`\n"
                            f"- **Validation:** `{meta['validation_status']}`\n"
                            f"- **Nodes Executed:** `{' → '.join(meta['trace'])}`"
                        )
                        if meta["sources"]:
                            st.markdown("**📄 Sources**")
                            for idx, src in enumerate(meta["sources"], 1):
                                st.markdown(f"**{idx}. {src['source']}**")
                                st.caption(src["content"][:250] + "...")

                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": answer, "meta": meta}
                    )
                except Exception as exc:
                    err_msg = safe_error_message(exc)
                    st.error(f"❌ {err_msg}")
