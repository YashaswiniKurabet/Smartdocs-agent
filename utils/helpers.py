"""Helper functions for configuration, validation, and safe API key access."""

import os
from typing import Optional

from dotenv import load_dotenv

from utils.logging_config import logger

ALLOWED_EXTENSIONS = {"pdf", "txt", "docx"}
MAX_FILE_SIZE_MB = 25


def get_groq_api_key() -> str:
    """Safely retrieve GROQ_API_KEY from environment or Streamlit secrets.

    Never logs or exposes the key value. Returns an empty string if unset
    or if it still contains the placeholder value.
    """
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()

    if not api_key:
        try:
            import streamlit as st

            api_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        except Exception:
            # Running outside Streamlit or no secrets.toml configured
            api_key = ""

    if api_key == "your_groq_api_key_here":
        return ""

    return api_key


def get_groq_model_name() -> str:
    """Return the configured Groq model name."""
    load_dotenv()
    return os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip() or "llama-3.1-8b-instant"


def mask_api_key(api_key: Optional[str]) -> str:
    """Return a masked representation of an API key for safe diagnostics."""
    if not api_key:
        return "<not-set>"
    if len(api_key) <= 8:
        return "****"
    return f"{api_key[:4]}...{api_key[-4:]}"


def validate_uploaded_file(filename: str, size_bytes: int) -> tuple[bool, str]:
    """Validate file extension and size before processing."""
    if not filename or "." not in filename:
        return False, "Invalid file name."

    ext = filename.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file type '.{ext}'. Allowed: PDF, TXT, DOCX."

    max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    if size_bytes <= 0:
        return False, f"File '{filename}' is empty."
    if size_bytes > max_bytes:
        return False, f"File '{filename}' exceeds {MAX_FILE_SIZE_MB} MB limit."

    return True, ""


def validate_query(query: str) -> tuple[bool, str]:
    """Validate that a user query is non-empty and within a reasonable length."""
    cleaned = (query or "").strip()
    if not cleaned:
        return False, "Please enter a question."
    if len(cleaned) > 2000:
        return False, "Question is too long (maximum 2000 characters)."
    return True, cleaned


def safe_error_message(exc: Exception) -> str:
    """Convert an exception into a user-friendly message without leaking secrets."""
    msg = str(exc).lower()
    logger.error("Operation failed: %s", type(exc).__name__)
    if "api_key" in msg or "authentication" in msg or "401" in msg or "invalid api key" in msg:
        return "Authentication failed with Groq API. Please verify your GROQ_API_KEY."
    if "rate limit" in msg or "429" in msg:
        return "Groq API rate limit reached. Please wait a moment and try again."
    if "connection" in msg or "timeout" in msg:
        return "Network error while contacting the LLM service. Please try again."
    return f"An error occurred while processing your request: {type(exc).__name__}."
