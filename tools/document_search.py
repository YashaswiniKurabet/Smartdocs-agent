"""Document Search Tool using the FAISS vector store."""

from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool

from services.vector_store import retrieve_relevant_chunks
from utils.logging_config import logger


def create_document_search_tool(vector_store: FAISS, top_k: int = 4):
    """Create a LangChain tool bound to the active FAISS vector store."""

    @tool("document_search")
    def document_search_tool(query: str) -> str:
        """Search uploaded company documents for passages relevant to a query."""
        logger.info("Executing document_search tool for query: %s", query[:80])
        docs = retrieve_relevant_chunks(vector_store, query, k=top_k)
        if not docs:
            return "No relevant passages found in the uploaded documents."

        formatted = []
        for idx, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            formatted.append(f"[{idx}] Source: {source}\n{doc.page_content}")
        return "\n\n".join(formatted)

    return document_search_tool
