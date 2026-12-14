"""Sentence Transformer embedding service."""

from langchain_community.embeddings import SentenceTransformerEmbeddings

from utils.logging_config import logger

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def get_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformerEmbeddings:
    """Create and return the SentenceTransformerEmbeddings instance."""
    logger.info("Initializing SentenceTransformer embeddings (%s)", model_name)
    return SentenceTransformerEmbeddings(model_name=model_name)
