"""LangGraph workflow builder for SmartDocs Agent 2.0."""

from langchain_community.vectorstores import FAISS
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from agent.nodes import SmartDocsNodes
from agent.routing import route_after_retrieval, route_after_validation
from agent.state import AgentState


def create_checkpointer() -> MemorySaver:
    """Create an in-memory LangGraph checkpointer for conversation memory."""
    return MemorySaver()


def build_smartdocs_graph(
    llm: BaseChatModel,
    vector_store: FAISS,
    top_k: int = 4,
    checkpointer: MemorySaver | None = None,
):
    """Compile and return the SmartDocs LangGraph workflow."""
    nodes = SmartDocsNodes(llm=llm, vector_store=vector_store, top_k=top_k)

    workflow = StateGraph(AgentState)

    workflow.add_node("classify_question", nodes.classify_question)
    workflow.add_node("retrieve_documents", nodes.retrieve_documents)
    workflow.add_node("document_search_tool", nodes.run_document_search_tool)
    workflow.add_node("summarization_tool", nodes.run_summarization_tool)
    workflow.add_node("keyword_extraction_tool", nodes.run_keyword_extraction_tool)
    workflow.add_node("generate_answer", nodes.generate_answer)
    workflow.add_node("validate_answer", nodes.validate_answer)
    workflow.add_node("fallback_response", nodes.fallback_response)

    workflow.set_entry_point("classify_question")
    workflow.add_edge("classify_question", "retrieve_documents")

    workflow.add_conditional_edges(
        "retrieve_documents",
        route_after_retrieval,
        {
            "document_search_tool": "document_search_tool",
            "summarization_tool": "summarization_tool",
            "keyword_extraction_tool": "keyword_extraction_tool",
            "generate_answer": "generate_answer",
            "fallback_response": "fallback_response",
        },
    )

    workflow.add_edge("document_search_tool", "generate_answer")
    workflow.add_edge("summarization_tool", "generate_answer")
    workflow.add_edge("keyword_extraction_tool", "generate_answer")

    workflow.add_edge("generate_answer", "validate_answer")

    workflow.add_conditional_edges(
        "validate_answer",
        route_after_validation,
        {
            "retrieve_documents": "retrieve_documents",
            "fallback_response": "fallback_response",
            "end": END,
        },
    )

    workflow.add_edge("fallback_response", END)

    memory = checkpointer if checkpointer is not None else create_checkpointer()
    return workflow.compile(checkpointer=memory)
