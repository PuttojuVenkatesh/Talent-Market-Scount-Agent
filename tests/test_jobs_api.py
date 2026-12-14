"""Unit tests for Phase 2 schemas, state initialization, and Adzuna API tool."""

import json

import httpx
import pytest
from pydantic import ValidationError

from src.config import Settings
from src.schemas import HiringRequest
from src.state import create_initial_state
from src.tools.jobs_api import fetch_adzuna_jobs, search_jobs_tool


def _make_test_settings() -> Settings:
    """Create an in-memory Settings object without reading .env from disk."""
    return Settings(
        _env_file=None,
        gemini_api_key="test-gemini-key",
        adzuna_app_id="test-app-id",
        adzuna_app_key="test-app-key",
        adzuna_country="us",
        request_timeout_seconds=5.0,
    )


def test_hiring_request_normalizes_fields() -> None:
    """HiringRequest should strip text, uppercase currency, and lowercase country."""
    req = HiringRequest(
        role="  Data Analyst ",
        location=" Bangalore ",
        currency=" inr ",
        country_code=" IN ",
    )
    assert req.role == "Data Analyst"
    assert req.location == "Bangalore"
    assert req.currency == "INR"
    assert req.country_code == "in"


def test_hiring_request_rejects_blank_role() -> None:
    """Blank whitespace role should raise ValidationError."""
    with pytest.raises(ValidationError):
        HiringRequest(role="   ", location="Austin, TX")


def test_create_initial_state_defaults() -> None:
    """Initial state should start clean with zero retries and empty posting lists."""
    state = create_initial_state("  Engineer, Texas  ")
    assert state["raw_query"] == "Engineer, Texas"
    assert state["retry_count"] == 0
    assert state["raw_postings"] == []
    assert state["deduped_postings"] == []
    assert state["messages"] == []
    assert state["error"] is None


def test_fetch_adzuna_jobs_parses_valid_response() -> None:
    """Valid Adzuna JSON should normalize cleanly into JobPosting models."""
    sample_payload = {
        "count": 42,
        "results": [
            {
                "id": "12345",
                "title": "<strong>Senior</strong> Data Analyst",
                "company": {"display_name": "Acme Corp"},
                "location": {"display_name": "Bangalore, Karnataka"},
                "description": "SQL and Python required.",
                "salary_min": 1200000,
                "salary_max": 1800000,
                "salary_is_predicted": "0",
                "created": "2026-12-01T10:00:00Z",
                "redirect_url": "https://example.com/job/12345",
                "category": {"label": "IT Jobs"},
                "contract_type": "permanent",
            },
            {
                # Missing company and salary fields should still parse gracefully.
                "id": "67890",
                "title": "Junior Data Analyst",
                "description": "Excel and SQL.",
            },
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/api/jobs/in/search/1"
        assert request.url.params["what"] == "Data Analyst"
        assert request.url.params["where"] == "Bangalore"
        return httpx.Response(200, json=sample_payload)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = fetch_adzuna_jobs(
        query="Data Analyst",
        location="Bangalore",
        country_code="in",
        settings=_make_test_settings(),
        client=client,
    )

    assert result.error is None
    assert result.total_available == 42
    assert len(result.postings) == 2

    first = result.postings[0]
    assert first.title == "Senior Data Analyst"
    assert first.company == "Acme Corp"
    assert first.currency == "INR"
    assert first.salary_min == 1200000.0
    assert first.salary_is_predicted is False

    second = result.postings[1]
    assert second.company == "Unknown"
    assert second.salary_min is None


def test_fetch_adzuna_jobs_handles_timeout_gracefully() -> None:
    """TimeoutException should return a graceful error instead of crashing."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = fetch_adzuna_jobs(
        query="Data Analyst",
        settings=_make_test_settings(),
        client=client,
    )

    assert result.postings == []
    assert result.error is not None
    assert "timed out" in result.error.lower()


def test_fetch_adzuna_jobs_handles_rate_limit_and_auth_errors() -> None:
    """HTTP 429 and 401 responses should return readable error messages."""

    def rate_limit_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate limit"})

    def auth_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "unauthorized"})

    rate_result = fetch_adzuna_jobs(
        query="Data Analyst",
        settings=_make_test_settings(),
        client=httpx.Client(transport=httpx.MockTransport(rate_limit_handler)),
    )
    assert rate_result.error is not None
    assert "429" in rate_result.error

    auth_result = fetch_adzuna_jobs(
        query="Data Analyst",
        settings=_make_test_settings(),
        client=httpx.Client(transport=httpx.MockTransport(auth_handler)),
    )
    assert auth_result.error is not None
    assert "authentication" in auth_result.error.lower()


def test_fetch_adzuna_jobs_rejects_empty_query() -> None:
    """Empty query should fail gracefully before making an HTTP request."""
    result = fetch_adzuna_jobs(query="   ", settings=_make_test_settings())
    assert result.postings == []
    assert result.error == "Search query cannot be empty."


def test_search_jobs_tool_invokes_and_returns_dict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LangChain @tool wrapper should return a JSON-serializable dict."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("ADZUNA_APP_ID", "test-app-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-app-key")

    # Patch httpx.Client inside jobs_api to simulate HTTP 200 cleanly.
    def mock_get(self, url, params=None):  # noqa: ANN001, ANN202
        return httpx.Response(
            200,
            request=httpx.Request("GET", url, params=params),
            content=json.dumps({"count": 1, "results": [{"id": "1", "title": "ML Engineer"}]}),
        )

    monkeypatch.setattr(httpx.Client, "get", mock_get)

    output = search_jobs_tool.invoke(
        {"query": "ML Engineer", "location": "Austin", "country_code": "us"}
    )
    assert output["error"] is None
    assert output["total_available"] == 1
    assert output["postings"][0]["title"] == "ML Engineer"
