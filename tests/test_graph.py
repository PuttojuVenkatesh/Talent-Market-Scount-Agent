"""Unit and integration tests for Phase 3 LangGraph workflow and HITL resume."""

import json
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage

from src.graph.edges import route_after_intake
from src.graph.workflow import build_graph
from src.schemas import HiringRequest, IntakeAssessment, SearchPlan
from src.state import create_initial_state


class _FakeStructuredRunner:
    """Simulates llm.with_structured_output(Schema) deterministically for tests."""

    def __init__(self, schema: type[Any], responses: dict[str, Any]) -> None:
        self._schema = schema
        self._responses = responses

    def invoke(self, messages: list[Any]) -> Any:
        key = self._schema.__name__
        value = self._responses[key]
        if callable(value):
            return value(messages)
        return value


class _FakeToolRunner:
    """Simulates llm.bind_tools(tools) returning an AIMessage with tool_calls."""

    def __init__(self, tool_calls: list[dict[str, Any]]) -> None:
        self._tool_calls = tool_calls

    def invoke(self, messages: list[Any]) -> AIMessage:  # noqa: ARG002
        return AIMessage(content="", tool_calls=self._tool_calls)


class FakeChatModel:
    """Offline stand-in for ChatGoogleGenerativeAI supporting structured & tool calls."""

    def __init__(
        self,
        structured_responses: dict[str, Any],
        tool_calls: list[dict[str, Any]],
    ) -> None:
        self._structured_responses = structured_responses
        self._tool_calls = tool_calls

    def with_structured_output(self, schema: type[Any]) -> _FakeStructuredRunner:
        return _FakeStructuredRunner(schema, self._structured_responses)

    def bind_tools(self, tools: list[Any]) -> _FakeToolRunner:  # noqa: ARG002
        return _FakeToolRunner(self._tool_calls)


def _mock_adzuna_http(monkeypatch: pytest.MonkeyPatch, postings: list[dict[str, Any]]) -> None:
    """Patch httpx.Client.get so search_jobs_tool runs offline without real network calls."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("ADZUNA_APP_ID", "test-app-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-app-key")

    def fake_get(self, url, params=None):  # noqa: ANN001, ANN202
        return httpx.Response(
            200,
            request=httpx.Request("GET", url, params=params),
            content=json.dumps({"count": len(postings), "results": postings}),
        )

    monkeypatch.setattr(httpx.Client, "get", fake_get)


def test_route_after_intake_decisions() -> None:
    """Conditional edge should route ambiguous queries to clarify and clear ones to plan_search."""
    ambiguous = create_initial_state("Engineer, Texas")
    ambiguous["is_clear"] = False
    ambiguous["clarifying_questions"] = ["Which engineering specialty?"]
    assert route_after_intake(ambiguous) == "clarify"

    clear = create_initial_state("Data Analyst, Bangalore")
    clear["is_clear"] = True
    clear["clarifying_questions"] = []
    assert route_after_intake(clear) == "plan_search"


def test_clear_request_skips_interrupt_and_fetches_postings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clear request like 'Data Analyst, Bangalore' should run end-to-end without pausing."""
    _mock_adzuna_http(
        monkeypatch,
        [{"id": "101", "title": "Data Analyst", "company": {"display_name": "FinTech Co"}}],
    )

    fake_llm = FakeChatModel(
        structured_responses={
            "IntakeAssessment": IntakeAssessment(
                role="Data Analyst",
                location="Bangalore",
                country_code="in",
                is_clear=True,
                clarifying_questions=[],
            ),
            "SearchPlan": SearchPlan(
                title_variants=["Data Analyst", "Business Data Analyst"],
                location="Bangalore",
                country_code="in",
                max_days_old=30,
                target_postings=50,
            ),
        },
        tool_calls=[
            {
                "name": "search_jobs",
                "id": "call_1",
                "args": {
                    "query": "Data Analyst",
                    "location": "Bangalore",
                    "country_code": "in",
                    "results_per_page": 25,
                },
            }
        ],
    )

    graph = build_graph(llm=fake_llm)
    config = {"configurable": {"thread_id": "clear-thread-1"}}
    result = graph.invoke(create_initial_state("Data Analyst, Bangalore"), config=config)

    assert "__interrupt__" not in result
    assert result["is_clear"] is True
    assert result["request"].role == "Data Analyst"
    assert len(result["raw_postings"]) == 1
    assert result["raw_postings"][0].title == "Data Analyst"


def test_ambiguous_request_pauses_and_resumes_with_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ambiguous request like 'Engineer, Texas' must pause via interrupt() and resume."""
    from langgraph.types import Command

    _mock_adzuna_http(
        monkeypatch,
        [{"id": "202", "title": "Software Engineer", "company": {"display_name": "Austin Tech"}}],
    )

    fake_llm = FakeChatModel(
        structured_responses={
            "IntakeAssessment": IntakeAssessment(
                role="Engineer",
                location="Texas",
                country_code="us",
                is_clear=False,
                clarifying_questions=[
                    "Which engineering discipline (e.g., Software, Civil, Mechanical)?",
                    "Which city in Texas (e.g., Austin, Dallas) or statewide?",
                ],
            ),
            "HiringRequest": HiringRequest(
                role="Software Engineer",
                location="Austin, TX",
                country_code="us",
            ),
            "SearchPlan": SearchPlan(
                title_variants=["Software Engineer", "Backend Software Engineer"],
                location="Austin, TX",
                country_code="us",
                max_days_old=30,
                target_postings=50,
            ),
        },
        tool_calls=[
            {
                "name": "search_jobs",
                "id": "call_2",
                "args": {
                    "query": "Software Engineer",
                    "location": "Austin, TX",
                    "country_code": "us",
                    "results_per_page": 25,
                },
            }
        ],
    )

    graph = build_graph(llm=fake_llm)
    config = {"configurable": {"thread_id": "ambiguous-thread-1"}}

    # First invoke should pause at clarify_node
    paused = graph.invoke(create_initial_state("Engineer, Texas"), config=config)
    assert "__interrupt__" in paused
    questions = paused["__interrupt__"][0].value["questions"]
    assert len(questions) == 2

    # Resume on the exact same thread_id with Command(resume=...)
    resumed = graph.invoke(
        Command(resume=["Software Engineer", "Austin, TX"]),
        config=config,
    )
    assert "__interrupt__" not in resumed
    assert resumed["is_clear"] is True
    assert resumed["clarification_answers"] == ["Software Engineer", "Austin, TX"]
    assert resumed["request"].role == "Software Engineer"
    assert resumed["request"].location == "Austin, TX"
    assert len(resumed["raw_postings"]) == 1
    assert resumed["raw_postings"][0].company == "Austin Tech"
