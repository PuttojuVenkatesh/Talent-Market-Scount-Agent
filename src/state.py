"""Typed LangGraph state schema shared across all graph nodes."""

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from src.schemas import HiringRequest, JobPosting, SearchPlan


class AgentState(TypedDict):
    """Shared state object passed between LangGraph nodes and saved by checkpointer.

    Every node reads the fields it needs and returns a partial dictionary containing
    only the keys it updates. Fields using ``Annotated[..., reducer]`` append rather
    than overwrite.
    """

    # 1. Intake & clarification
    raw_query: str
    request: HiringRequest | None
    is_clear: bool
    clarifying_questions: list[str]
    clarification_answers: list[str]

    # 2. Search planning & retrieval
    search_plan: SearchPlan | None
    raw_postings: list[JobPosting]
    deduped_postings: list[JobPosting]
    retry_count: int
    search_notes: list[str]

    # 3. Conversation / tool-calling trace
    messages: Annotated[list[AnyMessage], add_messages]

    # 4. Graceful error tracking
    error: str | None


def create_initial_state(raw_query: str) -> AgentState:
    """Build a clean starting AgentState for a new terminal or API run."""
    return AgentState(
        raw_query=raw_query.strip(),
        request=None,
        is_clear=False,
        clarifying_questions=[],
        clarification_answers=[],
        search_plan=None,
        raw_postings=[],
        deduped_postings=[],
        retry_count=0,
        search_notes=[],
        messages=[],
        error=None,
    )
