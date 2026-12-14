"""Adzuna Jobs API client and LangChain @tool wrapper."""

import re
from typing import Any

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.schemas import JobPosting, JobSearchResult


ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "es": "EUR",
    "it": "EUR",
    "at": "EUR",
    "be": "EUR",
    "sg": "SGD",
    "nz": "NZD",
    "za": "ZAR",
    "br": "BRL",
    "pl": "PLN",
    "ch": "CHF",
    "mx": "MXN",
}

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _clean_text(value: Any, default: str = "") -> str:
    """Convert optional API text values to whitespace-clean plain text."""
    if value is None:
        return default
    text = _HTML_TAG_RE.sub("", str(value))
    return " ".join(text.split()) or default


def _parse_bool(value: Any) -> bool:
    """Parse Adzuna boolean flags that may arrive as '0', '1', int, or bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return False


def _parse_float(value: Any) -> float | None:
    """Safely convert numeric salary fields to float, returning None if invalid."""
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def _normalize_adzuna_item(raw_item: dict[str, Any], country_code: str) -> JobPosting | None:
    """Convert one raw Adzuna JSON result dictionary into a validated JobPosting."""
    posting_id = str(raw_item.get("id") or "").strip()
    title = _clean_text(raw_item.get("title"))
    if not posting_id or not title:
        return None

    company_obj = raw_item.get("company")
    company_name = (
        _clean_text(company_obj.get("display_name"), default="Unknown")
        if isinstance(company_obj, dict)
        else "Unknown"
    )

    location_obj = raw_item.get("location")
    location_name = (
        _clean_text(location_obj.get("display_name"), default="Unknown")
        if isinstance(location_obj, dict)
        else "Unknown"
    )

    category_obj = raw_item.get("category")
    category_label = (
        _clean_text(category_obj.get("label")) or None
        if isinstance(category_obj, dict)
        else None
    )

    currency = COUNTRY_CURRENCY_MAP.get(country_code.lower(), "USD")

    return JobPosting(
        posting_id=posting_id,
        title=title,
        company=company_name,
        location=location_name,
        country_code=country_code.lower(),
        description=_clean_text(raw_item.get("description")),
        salary_min=_parse_float(raw_item.get("salary_min")),
        salary_max=_parse_float(raw_item.get("salary_max")),
        salary_is_predicted=_parse_bool(raw_item.get("salary_is_predicted")),
        currency=currency,
        salary_period="annual",
        created_at=_clean_text(raw_item.get("created")) or None,
        redirect_url=_clean_text(raw_item.get("redirect_url")) or None,
        category=category_label,
        contract_type=_clean_text(raw_item.get("contract_type")) or None,
        source="adzuna",
    )


def fetch_adzuna_jobs(
    query: str,
    location: str = "",
    country_code: str | None = None,
    results_per_page: int = 25,
    page: int = 1,
    max_days_old: int | None = None,
    *,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
) -> JobSearchResult:
    """Fetch real job postings from the Adzuna REST API with graceful error handling.

    Args:
        query: Job title or keyword phrase (e.g., "Data Analyst").
        location: Optional city/state filter (e.g., "Bangalore" or "Austin, TX").
        country_code: Optional 2-letter Adzuna country code; defaults to settings.
        results_per_page: Number of postings to request (clamped to Adzuna's 1..50 limit).
        page: 1-based page number.
        max_days_old: Optional filter restricting postings to recent N days.
        settings: Optional Settings override (useful in tests).
        client: Optional httpx.Client override (useful with MockTransport in tests).

    Returns:
        JobSearchResult containing normalized JobPosting items or a graceful error.
    """
    active_settings = settings or get_settings()
    resolved_country = (country_code or active_settings.adzuna_country).strip().lower()
    clean_query = query.strip()
    clean_location = location.strip()
    safe_page = max(1, page)
    safe_per_page = max(1, min(results_per_page, 50))

    if not clean_query:
        return JobSearchResult(
            query_used=query,
            location_used=clean_location,
            country_code=resolved_country,
            page=safe_page,
            error="Search query cannot be empty.",
        )

    url = f"{ADZUNA_BASE_URL}/{resolved_country}/search/{safe_page}"
    params: dict[str, Any] = {
        "app_id": active_settings.adzuna_app_id.get_secret_value(),
        "app_key": active_settings.adzuna_app_key.get_secret_value(),
        "what": clean_query,
        "results_per_page": safe_per_page,
    }
    if clean_location:
        params["where"] = clean_location
    if max_days_old is not None and max_days_old > 0:
        params["max_days_old"] = max_days_old

    try:
        if client is not None:
            response = client.get(url, params=params)
        else:
            with httpx.Client(
                timeout=active_settings.request_timeout_seconds
            ) as managed_client:
                response = managed_client.get(url, params=params)

        response.raise_for_status()
        payload = response.json()
    except httpx.TimeoutException:
        return JobSearchResult(
            query_used=clean_query,
            location_used=clean_location,
            country_code=resolved_country,
            page=safe_page,
            error=(
                f"Adzuna API timed out after {active_settings.request_timeout_seconds}s."
            ),
        )
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in (401, 403):
            msg = "Adzuna API authentication failed (check ADZUNA_APP_ID / ADZUNA_APP_KEY)."
        elif status == 429:
            msg = "Adzuna API rate limit reached (HTTP 429). Please retry shortly."
        else:
            msg = f"Adzuna API returned HTTP {status}."
        return JobSearchResult(
            query_used=clean_query,
            location_used=clean_location,
            country_code=resolved_country,
            page=safe_page,
            error=msg,
        )
    except (httpx.RequestError, ValueError) as exc:
        return JobSearchResult(
            query_used=clean_query,
            location_used=clean_location,
            country_code=resolved_country,
            page=safe_page,
            error=f"Adzuna API request failed: {exc}",
        )

    raw_results = payload.get("results", [])
    if not isinstance(raw_results, list):
        return JobSearchResult(
            query_used=clean_query,
            location_used=clean_location,
            country_code=resolved_country,
            page=safe_page,
            error="Unexpected Adzuna API response format: 'results' was not a list.",
        )

    postings: list[JobPosting] = []
    for item in raw_results:
        if isinstance(item, dict):
            normalized = _normalize_adzuna_item(item, resolved_country)
            if normalized is not None:
                postings.append(normalized)

    total_available = int(payload.get("count") or len(postings))
    return JobSearchResult(
        postings=postings,
        total_available=max(0, total_available),
        query_used=clean_query,
        location_used=clean_location,
        country_code=resolved_country,
        page=safe_page,
    )


class SearchJobsInput(BaseModel):
    """Input schema guiding how the LLM calls search_jobs_tool."""

    query: str = Field(..., description="Job title or role keywords, e.g. 'Data Analyst'.")
    location: str = Field(
        default="",
        description="City, region, or state name, e.g. 'Bangalore' or 'Austin, TX'.",
    )
    country_code: str = Field(
        default="us",
        description="2-letter Adzuna country code: 'us', 'in', 'gb', 'ca', 'au', etc.",
    )
    results_per_page: int = Field(
        default=25,
        ge=1,
        le=50,
        description="Number of postings to fetch (1 to 50).",
    )
    page: int = Field(default=1, ge=1, description="1-based pagination page index.")
    max_days_old: int | None = Field(
        default=30,
        ge=1,
        le=365,
        description="Only include postings from the last N days (optional).",
    )


@tool("search_jobs", args_schema=SearchJobsInput)
def search_jobs_tool(
    query: str,
    location: str = "",
    country_code: str = "us",
    results_per_page: int = 25,
    page: int = 1,
    max_days_old: int | None = 30,
) -> dict[str, Any]:
    """Search real active job postings via the Adzuna Jobs API."""
    result = fetch_adzuna_jobs(
        query=query,
        location=location,
        country_code=country_code,
        results_per_page=results_per_page,
        page=page,
        max_days_old=max_days_old,
    )
    return result.model_dump()


if __name__ == "__main__":
    print("Running live Adzuna API smoke test for 'Data Analyst'...")
    live_result = fetch_adzuna_jobs(query="Data Analyst", results_per_page=3)
    if live_result.error:
        print(f"API returned graceful error: {live_result.error}")
        raise SystemExit(1)

    print(
        f"Fetched {len(live_result.postings)} postings "
        f"(total_available={live_result.total_available}, country={live_result.country_code}):"
    )
    for idx, job in enumerate(live_result.postings, start=1):
        print(
            f"  {idx}. {job.title} | {job.company} | {job.location} | "
            f"salary={job.salary_min}-{job.salary_max} {job.currency}"
        )
