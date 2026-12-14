"""Builds and compiles the Talent Market Scout LangGraph StateGraph."""

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.graph.edges import route_after_intake
from src.graph.nodes import make_nodes
from src.state import AgentState


def build_graph(
    *,
    llm: Any | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Compile the Talent Market Scout StateGraph with a checkpointer.

    Args:
        llm: Optional chat model override (useful for offline unit tests).
        checkpointer: Optional LangGraph checkpointer; defaults to MemorySaver().

    Returns:
        A compiled LangGraph ready for .invoke(...) and Command(resume=...).
    """
    nodes = make_nodes(llm=llm)

    builder = StateGraph(AgentState)
    builder.add_node("intake", nodes["intake"])
    builder.add_node("clarify", nodes["clarify"])
    builder.add_node("plan_search", nodes["plan_search"])
    builder.add_node("fetch_postings", nodes["fetch_postings"])

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {
            "clarify": "clarify",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_edge("fetch_postings", END)

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=active_checkpointer)
