"""Document loading and text chunking service for PDF, TXT, and DOCX files."""

import os
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.helpers import validate_uploaded_file
from utils.logging_config import logger


def load_document_from_path(file_path: str, source_name: str | None = None) -> list[Document]:
    """Load a PDF, TXT, or DOCX file from disk into LangChain Documents."""
    path = Path(file_path)
    ext = path.suffix.lstrip(".").lower()
    display_name = source_name or path.name

    if ext == "pdf":
        loader = PyPDFLoader(str(path))
    elif ext == "txt":
        loader = TextLoader(str(path), encoding="utf-8")
    elif ext == "docx":
        loader = Docx2txtLoader(str(path))
    else:
        raise ValueError(f"Unsupported file extension: .{ext}")

    loaded = loader.load()
    for doc in loaded:
        doc.metadata["source"] = display_name
    logger.info("Loaded %d page(s)/section(s) from '%s'", len(loaded), display_name)
    return loaded


def load_uploaded_files(uploaded_files: Iterable) -> tuple[list[Document], list[str]]:
    """Load Streamlit UploadedFile objects safely and clean up temporary files.

    Returns a tuple of (loaded_documents, error_messages).
    """
    documents: list[Document] = []
    errors: list[str] = []

    for uploaded in uploaded_files:
        filename = getattr(uploaded, "name", "unknown")
        raw_bytes = uploaded.getvalue() if hasattr(uploaded, "getvalue") else uploaded.read()

        is_valid, err = validate_uploaded_file(filename, len(raw_bytes))
        if not is_valid:
            errors.append(err)
            logger.warning("Skipped invalid file '%s': %s", filename, err)
            continue

        ext = filename.rsplit(".", 1)[-1].lower()
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                tmp.write(raw_bytes)
                temp_path = tmp.name

            docs = load_document_from_path(temp_path, source_name=filename)
            documents.extend(docs)
        except Exception as exc:
            msg = f"Failed to process '{filename}': {exc}"
            errors.append(msg)
            logger.error(msg)
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError as cleanup_err:
                    logger.warning("Could not remove temp file '%s': %s", temp_path, cleanup_err)

    return documents, errors


def split_documents(
    documents: Sequence[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split documents into overlapping chunks for embedding and retrieval."""
    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(list(documents))
    logger.info("Split %d document(s) into %d chunk(s)", len(documents), len(chunks))
    return chunks
