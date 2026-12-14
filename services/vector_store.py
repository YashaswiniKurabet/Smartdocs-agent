"""FAISS vector store creation and retrieval service."""

from typing import Sequence

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from utils.logging_config import logger


def create_vector_store(chunks: Sequence[Document], embeddings: Embeddings) -> FAISS | None:
    """Build an in-memory FAISS vector store from document chunks."""
    if not chunks:
        logger.warning("No document chunks provided; vector store not created.")
        return None
    vector_store = FAISS.from_documents(list(chunks), embeddings)
    logger.info("FAISS vector store built with %d chunk(s)", len(chunks))
    return vector_store


def retrieve_relevant_chunks(
    vector_store: FAISS,
    query: str,
    k: int = 4,
) -> list[Document]:
    """Retrieve the top-k relevant document chunks for a query."""
    if vector_store is None or not query.strip():
        return []
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    results = retriever.invoke(query)
    logger.info("Retrieved %d chunk(s) for query (k=%d)", len(results), k)
    return results
