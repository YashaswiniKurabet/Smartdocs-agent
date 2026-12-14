"""Node implementations for the SmartDocs LangGraph workflow."""

import json
import re
from typing import Sequence

from langchain_community.vectorstores import FAISS
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from agent.state import AgentState
from services.vector_store import retrieve_relevant_chunks
from tools.document_search import create_document_search_tool
from tools.keyword_extraction import create_keyword_extraction_tool
from tools.summarization import create_summarization_tool
from utils.logging_config import logger

VALID_QUESTION_TYPES = {
    "document_search",
    "summarization",
    "keyword_extraction",
    "general_qa",
}


def _format_chat_history(messages: Sequence[BaseMessage], max_turns: int = 6) -> str:
    """Format recent conversation messages into plain text for prompts."""
    if not messages:
        return "None"
    # Exclude the current trailing HumanMessage if it was just added for this turn
    history = list(messages[:-1]) if len(messages) > 1 else []
    if not history:
        return "None"

    recent = history[-max_turns:]
    lines = []
    for msg in recent:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


def _heuristic_intent(question: str) -> str:
    """Fallback intent classifier based on common keywords."""
    q = question.lower()
    if any(word in q for word in ["summarize", "summary", "overview", "tl;dr", "brief"]):
        return "summarization"
    if any(word in q for word in ["keyword", "keywords", "key terms", "topics", "entities", "extract"]):
        return "keyword_extraction"
    if any(word in q for word in ["search", "find", "locate", "where does", "which section"]):
        return "document_search"
    return "general_qa"


def _parse_json_object(text: str) -> dict | None:
    """Extract a JSON object from an LLM response string."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


class SmartDocsNodes:
    """Container for LangGraph nodes bound to an LLM, vector store, and tools."""

    def __init__(self, llm: BaseChatModel, vector_store: FAISS, top_k: int = 4):
        self.llm = llm
        self.vector_store = vector_store
        self.top_k = top_k

        self.document_search_tool = create_document_search_tool(vector_store, top_k=top_k)
        self.summarization_tool = create_summarization_tool(llm)
        self.keyword_extraction_tool = create_keyword_extraction_tool(llm)

    def classify_question(self, state: AgentState) -> dict:
        """Classify intent and rewrite follow-up questions using chat history."""
        question = (state.get("question") or "").strip()
        if not question and state.get("messages"):
            question = str(state["messages"][-1].content).strip()

        history_text = _format_chat_history(state.get("messages", []))
        trace = ["classify_question"]

        prompt = (
            "You are a query analyzer for a company document assistant.\n"
            "Given the conversation history and the user's latest question:\n"
            "1. Rewrite the latest question into a standalone question if it refers to earlier context.\n"
            "2. Classify the intent into EXACTLY ONE of:\n"
            "   - summarization (user wants a summary or overview)\n"
            "   - keyword_extraction (user wants keywords, topics, or key entities)\n"
            "   - document_search (user explicitly asks to search/find passages or sections)\n"
            "   - general_qa (user asks a specific question about company policies/documents)\n\n"
            'Respond ONLY with JSON: {"standalone_question": "...", "question_type": "..."}\n\n'
            f"Conversation History:\n{history_text}\n\n"
            f"Latest Question: {question}"
        )

        standalone = question
        qtype = _heuristic_intent(question)

        try:
            response = self.llm.invoke(prompt)
            parsed = _parse_json_object(response.content)
            if parsed:
                candidate_q = str(parsed.get("standalone_question", "")).strip()
                candidate_type = str(parsed.get("question_type", "")).strip()
                if candidate_q:
                    standalone = candidate_q
                if candidate_type in VALID_QUESTION_TYPES:
                    qtype = candidate_type
        except Exception as exc:
            logger.warning("Classification LLM call failed, using heuristic: %s", type(exc).__name__)

        logger.info("Classified question as '%s' | standalone='%s'", qtype, standalone[:80])
        return {
            "question": question,
            "standalone_question": standalone,
            "question_type": qtype,
            "selected_tool": "none",
            "tool_output": "",
            "retry_count": 0,
            "trace": trace,
        }

    def retrieve_documents(self, state: AgentState) -> dict:
        """Retrieve relevant document chunks from FAISS."""
        retry_count = state.get("retry_count", 0)
        query = state.get("standalone_question") or state.get("question") or ""
        k = self.top_k + (4 if retry_count > 0 else 0)

        trace = list(state.get("trace") or [])
        trace.append("retrieve_documents")

        docs = retrieve_relevant_chunks(self.vector_store, query, k=k)
        retrieved = [
            {
                "source": str(doc.metadata.get("source", "unknown")),
                "content": doc.page_content,
            }
            for doc in docs
        ]
        return {
            "retrieved_docs": retrieved,
            "trace": trace,
        }

    def run_document_search_tool(self, state: AgentState) -> dict:
        """Execute the LangChain document_search tool."""
        trace = list(state.get("trace") or [])
        trace.append("document_search_tool")

        query = state.get("standalone_question") or state.get("question") or ""
        output = self.document_search_tool.invoke({"query": query})
        return {
            "selected_tool": "document_search",
            "tool_output": str(output),
            "trace": trace,
        }

    def run_summarization_tool(self, state: AgentState) -> dict:
        """Execute the LangChain document_summarization tool."""
        trace = list(state.get("trace") or [])
        trace.append("summarization_tool")

        retrieved = state.get("retrieved_docs") or []
        combined = "\n\n".join(
            f"Source: {d['source']}\n{d['content']}" for d in retrieved
        )
        focus = state.get("standalone_question") or state.get("question") or ""
        output = self.summarization_tool.invoke({"content": combined, "focus": focus})
        return {
            "selected_tool": "document_summarization",
            "tool_output": str(output),
            "trace": trace,
        }

    def run_keyword_extraction_tool(self, state: AgentState) -> dict:
        """Execute the LangChain keyword_extraction tool."""
        trace = list(state.get("trace") or [])
        trace.append("keyword_extraction_tool")

        retrieved = state.get("retrieved_docs") or []
        combined = "\n\n".join(
            f"Source: {d['source']}\n{d['content']}" for d in retrieved
        )
        output = self.keyword_extraction_tool.invoke({"content": combined})
        return {
            "selected_tool": "keyword_extraction",
            "tool_output": str(output),
            "trace": trace,
        }

    def generate_answer(self, state: AgentState) -> dict:
        """Generate a grounded answer using Groq LLM, retrieved docs, and tool output."""
        trace = list(state.get("trace") or [])
        trace.append("generate_answer")

        question = state.get("standalone_question") or state.get("question") or ""
        retrieved = state.get("retrieved_docs") or []
        tool_output = state.get("tool_output") or ""
        history_text = _format_chat_history(state.get("messages", []))

        context = "\n\n".join(
            f"Source: {d['source']}\nContent: {d['content']}" for d in retrieved
        )
        tool_section = f"\n\nTool Analysis ({state.get('selected_tool', 'none')}):\n{tool_output}" if tool_output else ""

        prompt = (
            "You are SmartDocs Agent, an HR & Operations Q&A assistant for companies.\n"
            "Answer ONLY using the document information provided below.\n"
            "Do not make up facts, numbers, or policies.\n"
            "If the provided documents do not contain enough information to answer the question, "
            "respond with exactly: INSUFFICIENT_INFORMATION\n\n"
            f"Conversation History:\n{history_text}\n\n"
            f"Documents:\n{context}"
            f"{tool_section}\n\n"
            f"Question: {question}\n"
            "Give a clear, well-structured answer (use bullet points when helpful)."
        )

        response = self.llm.invoke(prompt)
        return {
            "answer": response.content.strip(),
            "trace": trace,
        }

    def validate_answer(self, state: AgentState) -> dict:
        """Verify that the generated answer is supported by retrieved document chunks."""
        trace = list(state.get("trace") or [])
        trace.append("validate_answer")

        answer = (state.get("answer") or "").strip()
        retrieved = state.get("retrieved_docs") or []
        retry_count = state.get("retry_count", 0)

        insufficient_markers = [
            "insufficient_information",
            "not enough information",
            "do not contain",
            "don't know",
            "cannot find",
            "not mentioned in the provided",
        ]
        lower_ans = answer.lower()

        if not answer or any(marker in lower_ans for marker in insufficient_markers):
            if retry_count < 1:
                logger.info("Validation triggered retrieval retry (retry_count=%d)", retry_count + 1)
                return {
                    "validation_status": "retry",
                    "validation_reason": "Initial retrieval did not yield enough information; broadening search.",
                    "retry_count": retry_count + 1,
                    "trace": trace,
                }
            return {
                "validation_status": "insufficient",
                "validation_reason": "Uploaded documents do not contain sufficient information.",
                "trace": trace,
            }

        context = "\n\n".join(d["content"] for d in retrieved)
        val_prompt = (
            "You are a strict fact-checking validator.\n"
            "Determine if the Answer is supported by the Document Context.\n"
            'Respond ONLY with JSON: {"supported": true/false, "reason": "short explanation"}\n\n'
            f"Document Context:\n{context}\n\n"
            f"Answer:\n{answer}"
        )

        supported = True
        reason = "Answer is grounded in retrieved document context."
        try:
            val_response = self.llm.invoke(val_prompt)
            parsed = _parse_json_object(val_response.content)
            if parsed is not None and "supported" in parsed:
                supported = bool(parsed["supported"])
                reason = str(parsed.get("reason", reason))
        except Exception as exc:
            logger.warning("Validation LLM check failed, accepting grounded answer: %s", type(exc).__name__)

        if not supported:
            if retry_count < 1:
                return {
                    "validation_status": "retry",
                    "validation_reason": reason,
                    "retry_count": retry_count + 1,
                    "trace": trace,
                }
            return {
                "validation_status": "insufficient",
                "validation_reason": reason,
                "trace": trace,
            }

        return {
            "validation_status": "supported",
            "validation_reason": reason,
            "messages": [AIMessage(content=answer)],
            "trace": trace,
        }

    def fallback_response(self, state: AgentState) -> dict:
        """Return a safe fallback message when documents lack sufficient information."""
        trace = list(state.get("trace") or [])
        trace.append("fallback_response")

        fallback_msg = (
            "I could not find enough information in the uploaded documents to answer this question accurately. "
            "Please upload the relevant policy or SOP document, or rephrase your question."
        )
        return {
            "answer": fallback_msg,
            "validation_status": "insufficient",
            "messages": [AIMessage(content=fallback_msg)],
            "trace": trace,
        }
