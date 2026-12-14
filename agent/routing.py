"""Conditional routing functions for the SmartDocs LangGraph workflow."""

from agent.state import AgentState


def route_after_retrieval(state: AgentState) -> str:
    """Route to the appropriate agent tool or answer generation after retrieval."""
    retrieved = state.get("retrieved_docs") or []
    if not retrieved:
        return "fallback_response"

    question_type = state.get("question_type", "general_qa")
    if question_type == "summarization":
        return "summarization_tool"
    if question_type == "keyword_extraction":
        return "keyword_extraction_tool"
    if question_type == "document_search":
        return "document_search_tool"
    return "generate_answer"


def route_after_validation(state: AgentState) -> str:
    """Route based on whether the generated answer is supported by documents."""
    status = state.get("validation_status", "supported")
    if status == "retry":
        return "retrieve_documents"
    if status == "insufficient":
        return "fallback_response"
    return "end"
