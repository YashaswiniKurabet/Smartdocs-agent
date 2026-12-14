"""Document Summarization Tool using Groq LLM."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import tool

from utils.logging_config import logger


def create_summarization_tool(llm: BaseChatModel):
    """Create a LangChain tool that summarizes retrieved document content."""

    @tool("document_summarization")
    def document_summarization_tool(content: str, focus: str = "") -> str:
        """Summarize uploaded company document content concisely, optionally around a focus topic."""
        logger.info("Executing document_summarization tool (focus=%s)", focus[:60] if focus else "none")
        if not content or not content.strip():
            return "No document content was provided to summarize."

        focus_instruction = f"Focus specifically on: {focus}\n" if focus.strip() else ""
        prompt = (
            "You are a company knowledge assistant.\n"
            "Summarize the following document excerpts clearly and concisely using bullet points.\n"
            "Only include facts present in the provided text. Do not invent details.\n"
            f"{focus_instruction}\n"
            f"Document Content:\n{content}\n\n"
            "Summary:"
        )
        response = llm.invoke(prompt)
        return response.content.strip()

    return document_summarization_tool
