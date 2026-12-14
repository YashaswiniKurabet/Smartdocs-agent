"""State definition for the SmartDocs LangGraph workflow."""

from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """Shared state passed between nodes in the SmartDocs LangGraph workflow.

    Attributes:
        messages: Conversation history managed by LangGraph's add_messages reducer.
        question: The raw user question for the current turn.
        standalone_question: Context-resolved question used for vector retrieval.
        question_type: Classified intent ('document_search', 'summarization',
            'keyword_extraction', or 'general_qa').
        selected_tool: Name of the LangChain tool executed, if any.
        retrieved_docs: List of retrieved chunks with 'source' and 'content'.
        tool_output: Output produced by the selected agent tool.
        answer: Generated answer for the current question.
        validation_status: Result of answer validation ('supported', 'retry', 'insufficient').
        validation_reason: Short explanation from the validation step.
        retry_count: Number of retrieval retries attempted for the current turn.
        trace: Ordered list of node names executed during the turn.
    """

    messages: Annotated[Sequence[BaseMessage], add_messages]
    question: str
    standalone_question: str
    question_type: str
    selected_tool: str
    retrieved_docs: list[dict[str, str]]
    tool_output: str
    answer: str
    validation_status: str
    validation_reason: str
    retry_count: int
    trace: list[str]
