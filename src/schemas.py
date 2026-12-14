"""Pydantic data models shared across the Talent Market Scout agent."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


WorkMode = Literal["remote", "onsite", "hybrid", "any"]
SalaryPeriod = Literal["annual", "hourly", "monthly", "unknown"]


class HiringRequest(BaseModel):
    """Structured representation of the user's hiring request."""

    role: str = Field(..., min_length=1, description="Target job role or title.")
    location: str = Field(..., min_length=1, description="Target city, state, or country.")
    seniority: str | None = Field(
        default=None,
        description="Optional seniority level (e.g., Junior, Mid, Senior, Lead).",
    )
    work_mode: WorkMode = Field(
        default="any",
        description="Preferred work arrangement: remote, onsite, hybrid, or any.",
    )
    currency: str | None = Field(
        default=None,
        description="Optional preferred 3-letter currency code (e.g., USD, INR, GBP).",
    )
    country_code: str | None = Field(
        default=None,
        description="Optional 2-letter Adzuna country code (e.g., us, in, gb).",
    )

    @field_validator("role", "location")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        """Ensure required text fields are not blank whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str | None) -> str | None:
        """Uppercase optional currency codes such as 'usd' -> 'USD'."""
        if value is None:
            return None
        cleaned = value.strip().upper()
        return cleaned or None

    @field_validator("country_code")
    @classmethod
    def normalize_country_code(cls, value: str | None) -> str | None:
        """Lowercase optional 2-letter country codes such as 'IN' -> 'in'."""
        if value is None:
            return None
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        if len(cleaned) != 2 or not cleaned.isalpha():
            raise ValueError("country_code must be a 2-letter alphabetic code.")
        return cleaned


class IntakeAssessment(BaseModel):
    """Structured output produced by the intake node to check request clarity."""

    role: str = Field(..., min_length=1, description="Extracted target job role.")
    location: str = Field(..., min_length=1, description="Extracted target location.")
    seniority: str | None = Field(default=None, description="Optional seniority level.")
    work_mode: WorkMode = Field(default="any", description="Work arrangement preference.")
    currency: str | None = Field(default=None, description="Optional 3-letter currency code.")
    country_code: str | None = Field(
        default=None,
        description="Inferred 2-letter Adzuna country code (e.g., us, in, gb).",
    )
    is_clear: bool = Field(
        ...,
        description="True if role and location are specific enough to run a targeted job search.",
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions if is_clear is False.",
    )
    clarity_reason: str = Field(
        default="",
        description="Brief explanation of why the request is clear or ambiguous.",
    )


class SearchPlan(BaseModel):
    """Search strategy planned before calling the jobs API."""

    title_variants: list[str] = Field(
        ...,
        min_length=1,
        description="One or more job title queries to search.",
    )
    location: str = Field(..., min_length=1, description="Normalized location filter.")
    country_code: str = Field(
        ...,
        min_length=2,
        max_length=2,
        description="2-letter Adzuna country code for the search endpoint.",
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Maximum posting age in days.",
    )
    target_postings: int = Field(
        default=50,
        ge=5,
        le=250,
        description="Target number of postings to gather before analysis.",
    )
    rationale: str = Field(
        default="",
        description="Brief explanation of why these search parameters were chosen.",
    )


class JobPosting(BaseModel):
    """Normalized job posting extracted from the Adzuna Jobs API."""

    posting_id: str = Field(..., min_length=1, description="Unique ID from the jobs API.")
    title: str = Field(..., min_length=1, description="Job posting title.")
    company: str = Field(default="Unknown", description="Hiring company name.")
    location: str = Field(default="Unknown", description="Posting location text.")
    country_code: str = Field(default="us", description="Adzuna country code used.")
    description: str = Field(default="", description="Job description snippet or full text.")
    salary_min: float | None = Field(default=None, description="Minimum listed salary.")
    salary_max: float | None = Field(default=None, description="Maximum listed salary.")
    salary_is_predicted: bool = Field(
        default=False,
        description="True when Adzuna estimated the salary instead of employer disclosure.",
    )
    currency: str = Field(default="USD", description="3-letter currency code.")
    salary_period: SalaryPeriod = Field(
        default="annual",
        description="Pay period for salary_min/salary_max.",
    )
    created_at: str | None = Field(default=None, description="ISO timestamp when posted.")
    redirect_url: str | None = Field(default=None, description="Original job listing URL.")
    category: str | None = Field(default=None, description="Job category label.")
    contract_type: str | None = Field(default=None, description="Contract/employment type.")
    source: str = Field(default="adzuna", description="Origin API name.")


class JobSearchResult(BaseModel):
    """Structured result returned by the jobs API client and @tool."""

    postings: list[JobPosting] = Field(
        default_factory=list,
        description="Normalized postings retrieved on this call.",
    )
    total_available: int = Field(
        default=0,
        ge=0,
        description="Total matching postings reported by the API.",
    )
    query_used: str = Field(..., description="Exact query string sent to the API.")
    location_used: str = Field(default="", description="Exact location filter sent to the API.")
    country_code: str = Field(..., description="2-letter country code queried.")
    page: int = Field(default=1, ge=1, description="1-based page index fetched.")
    error: str | None = Field(
        default=None,
        description="Graceful error message if the API call failed.",
    )
