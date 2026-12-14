"""Conditional routing functions for the LangGraph StateGraph."""

from typing import Literal

from src.state import AgentState


def route_after_intake(state: AgentState) -> Literal["clarify", "plan_search"]:
    """Decide whether to pause for user clarification or proceed straight to planning."""
    if not state.get("is_clear", False) and state.get("clarifying_questions"):
        return "clarify"
    return "plan_search"
