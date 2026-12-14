"""Keyword Extraction Tool using Groq LLM."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import tool

from utils.logging_config import logger


def create_keyword_extraction_tool(llm: BaseChatModel):
    """Create a LangChain tool that extracts keywords, topics, and entities from documents."""

    @tool("keyword_extraction")
    def keyword_extraction_tool(content: str) -> str:
        """Extract important keywords, topics, policies, and named entities from document content."""
        logger.info("Executing keyword_extraction tool")
        if not content or not content.strip():
            return "No document content was provided for keyword extraction."

        prompt = (
            "You are a company knowledge assistant.\n"
            "Extract the key information from the document excerpts below.\n"
            "Group the output into:\n"
            "- **Key Topics & Policies**\n"
            "- **Important Keywords & Terms**\n"
            "- **Roles, Teams, or Entities Mentioned**\n\n"
            "Only extract items that appear in the provided text.\n\n"
            f"Document Content:\n{content}\n\n"
            "Extracted Keywords:"
        )
        response = llm.invoke(prompt)
        return response.content.strip()

    return keyword_extraction_tool
