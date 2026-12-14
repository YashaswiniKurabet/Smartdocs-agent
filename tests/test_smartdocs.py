"""Unit and integration tests for SmartDocs Agent 2.0."""

import io
import json
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent.graph import build_smartdocs_graph, create_checkpointer
from services.document_loader import load_document_from_path, load_uploaded_files, split_documents
from services.embeddings import get_embeddings
from services.vector_store import create_vector_store, retrieve_relevant_chunks
from tools.document_search import create_document_search_tool
from tools.keyword_extraction import create_keyword_extraction_tool
from tools.summarization import create_summarization_tool
from utils.helpers import (
    get_groq_api_key,
    mask_api_key,
    safe_error_message,
    validate_query,
    validate_uploaded_file,
)


class ScriptedChatModel(BaseChatModel):
    """Deterministic fake chat model for testing LangGraph nodes and tools offline."""

    @property
    def _llm_type(self) -> str:
        return "scripted-test-llm"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        prompt = str(messages[-1].content)

        # 1. Classification node
        if "You are a query analyzer" in prompt:
            latest_q = prompt.split("Latest Question:")[-1].strip().lower()
            if "carry those forward" in latest_q:
                content = json.dumps(
                    {
                        "standalone_question": "Can employees carry unused annual leave days forward?",
                        "question_type": "general_qa",
                    }
                )
            elif "summarize" in latest_q:
                content = json.dumps(
                    {"standalone_question": "Summarize the HR leave policy.", "question_type": "summarization"}
                )
            elif "keyword" in latest_q:
                content = json.dumps(
                    {"standalone_question": "Extract keywords from IT security SOP.", "question_type": "keyword_extraction"}
                )
            elif "search" in latest_q:
                content = json.dumps(
                    {"standalone_question": "Search for VPN rules.", "question_type": "document_search"}
                )
            else:
                content = json.dumps(
                    {"standalone_question": prompt.split("Latest Question:")[-1].strip(), "question_type": "general_qa"}
                )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

        # 2. Summarization tool
        if "Summarize the following document excerpts" in prompt:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="- Employees get 20 annual leave days."))]
            )

        # 3. Keyword extraction tool
        if "Extract the key information from the document excerpts" in prompt:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="- **Keywords**: MFA, WireGuard, BitLocker"))]
            )

        # 4. Validation node
        if "You are a strict fact-checking validator" in prompt:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content='{"supported": true, "reason": "Grounded in context."}'))]
            )

        # 5. Answer generation node
        if "stock option" in prompt.lower():
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="INSUFFICIENT_INFORMATION"))])
        if "carry unused annual leave" in prompt.lower():
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="Up to 5 unused annual leave days can be carried forward."))]
            )
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="Full-time employees receive 20 paid annual leave days."))]
        )


class DummyUploadedFile:
    """Mimics a Streamlit UploadedFile object for testing."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._buf = io.BytesIO(data)

    def getvalue(self) -> bytes:
        return self._buf.getvalue()


def test_helpers_validation_and_api_key(monkeypatch):
    ok, _ = validate_uploaded_file("policy.pdf", 1024)
    assert ok is True

    bad_ext, msg = validate_uploaded_file("malware.exe", 1024)
    assert bad_ext is False and "Unsupported" in msg

    empty_file, _ = validate_uploaded_file("empty.txt", 0)
    assert empty_file is False

    q_ok, q_clean = validate_query("  What is the leave policy?  ")
    assert q_ok is True and q_clean == "What is the leave policy?"

    q_bad, _ = validate_query("   ")
    assert q_bad is False

    assert mask_api_key("gsk_1234567890abcd") == "gsk_...abcd"
    assert "Authentication failed" in safe_error_message(Exception("401 invalid api key"))

    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")
    assert get_groq_api_key() == ""


def test_document_loader_and_cleanup():
    sample = DummyUploadedFile("test_policy.txt", b"Employees receive 20 annual leave days per year.")
    docs, errors = load_uploaded_files([sample])
    assert errors == []
    assert len(docs) == 1
    assert docs[0].metadata["source"] == "test_policy.txt"

    chunks = split_documents(docs, chunk_size=50, chunk_overlap=10)
    assert len(chunks) >= 1


def test_faiss_retrieval_on_sample_docs():
    sample_dir = Path(__file__).resolve().parent.parent / "evaluation" / "sample_docs"
    docs = load_document_from_path(str(sample_dir / "company_hr_policy.txt"))
    chunks = split_documents(docs)
    embeddings = get_embeddings()
    vs = create_vector_store(chunks, embeddings)
    assert vs is not None

    results = retrieve_relevant_chunks(vs, "How many annual leave days?", k=2)
    assert len(results) > 0
    assert "20 paid annual leave days" in results[0].page_content


def test_tools_and_langgraph_workflow_with_memory():
    sample_dir = Path(__file__).resolve().parent.parent / "evaluation" / "sample_docs"
    docs = []
    for p in sorted(sample_dir.glob("*.txt")):
        docs.extend(load_document_from_path(str(p)))
    chunks = split_documents(docs)
    vs = create_vector_store(chunks, get_embeddings())
    llm = ScriptedChatModel()

    # Verify individual tools work
    search_tool = create_document_search_tool(vs, top_k=2)
    assert "WireGuard" in search_tool.invoke({"query": "VPN rules"})

    sum_tool = create_summarization_tool(llm)
    assert "20 annual leave days" in sum_tool.invoke({"content": "20 annual leave days", "focus": ""})

    kw_tool = create_keyword_extraction_tool(llm)
    assert "MFA" in kw_tool.invoke({"content": "MFA and WireGuard"})

    # Verify LangGraph routing, memory, and fallback
    checkpointer = create_checkpointer()
    graph = build_smartdocs_graph(llm=llm, vector_store=vs, top_k=3, checkpointer=checkpointer)
    thread_cfg = {"configurable": {"thread_id": "test-thread-1"}}

    # Turn 1: General QA
    res1 = graph.invoke(
        {"messages": [HumanMessage(content="What is the leave policy?")], "question": "What is the leave policy?"},
        config=thread_cfg,
    )
    assert res1["validation_status"] == "supported"
    assert "20" in res1["answer"]
    assert "classify_question" in res1["trace"]
    assert "validate_answer" in res1["trace"]

    # Turn 2: Follow-up using memory
    res2 = graph.invoke(
        {"messages": [HumanMessage(content="Can they carry those forward?")], "question": "Can they carry those forward?"},
        config=thread_cfg,
    )
    assert "carry unused annual leave" in res2["standalone_question"].lower()
    assert "5 unused annual leave days" in res2["answer"]

    # Turn 3: Summarization tool routing
    res3 = graph.invoke(
        {"messages": [HumanMessage(content="Summarize the HR policy")], "question": "Summarize the HR policy"},
        config=thread_cfg,
    )
    assert res3["question_type"] == "summarization"
    assert res3["selected_tool"] == "document_summarization"
    assert "summarization_tool" in res3["trace"]

    # Turn 4: Keyword extraction tool routing
    res4 = graph.invoke(
        {"messages": [HumanMessage(content="Extract keywords from IT SOP")], "question": "Extract keywords from IT SOP"},
        config=thread_cfg,
    )
    assert res4["question_type"] == "keyword_extraction"
    assert res4["selected_tool"] == "keyword_extraction"

    # Turn 5: Unsupported question -> retry -> fallback
    res5 = graph.invoke(
        {"messages": [HumanMessage(content="What is the stock option vesting?")], "question": "What is the stock option vesting?"},
        config=thread_cfg,
    )
    assert res5["validation_status"] == "insufficient"
    assert "fallback_response" in res5["trace"]
    assert "could not find enough information" in res5["answer"].lower()
