"""Node functions for the Talent Market Scout LangGraph workflow."""

import json
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from src.config import get_settings
from src.llm import get_chat_model
from src.schemas import HiringRequest, IntakeAssessment, JobPosting, JobSearchResult, SearchPlan
from src.state import AgentState
from src.tools.jobs_api import fetch_adzuna_jobs, search_jobs_tool


_COUNTRY_ALIASES = {
    "uk": "gb",
    "usa": "us",
    "india": "in",
}


def _normalize_country_code(code: str | None, fallback: str = "us") -> str:
    """Normalize common country aliases (e.g. 'uk' -> 'gb') to 2-letter Adzuna codes."""
    if not code:
        return fallback
    cleaned = code.strip().lower()
    cleaned = _COUNTRY_ALIASES.get(cleaned, cleaned)
    if len(cleaned) == 2 and cleaned.isalpha():
        return cleaned
    return fallback


def _normalize_answers(resume_payload: Any) -> list[str]:
    """Convert whatever payload Command(resume=...) provides into a list of strings."""
    if isinstance(resume_payload, list):
        return [str(item).strip() for item in resume_payload if str(item).strip()]
    if isinstance(resume_payload, dict):
        return [f"{k}: {v}".strip() for k, v in resume_payload.items() if str(v).strip()]
    text = str(resume_payload or "").strip()
    return [text] if text else []


def make_nodes(llm: Any | None = None) -> dict[str, Callable[[AgentState], dict[str, Any]]]:
    """Build all graph node functions bound to an optional LLM override.

    Injecting ``llm`` makes the entire graph testable offline with a fake model
    while defaulting to real Google Gemini in normal terminal runs.
    """

    def _model() -> Any:
        return llm if llm is not None else get_chat_model()

    def intake_node(state: AgentState) -> dict[str, Any]:
        """Parse the raw hiring request and decide if clarifying questions are needed."""
        raw_query = state["raw_query"].strip()
        if not raw_query:
            return {
                "request": None,
                "is_clear": False,
                "clarifying_questions": [
                    "Which job role (and specialty) are you hiring for?",
                    "Which target city or region should we search?",
                ],
                "search_notes": state["search_notes"]
                + ["Intake received an empty query; asking user for role and location."],
            }

        system_prompt = (
            "You are a Talent Market Scout intake specialist.\n"
            "Extract the hiring request fields and determine whether the request is specific "
            "enough to run a reliable job market search.\n"
            "Mark is_clear=False and ask 1 to 3 concise, targeted clarifying_questions if:\n"
            "- The job title is overly generic (e.g., 'Engineer', 'Developer', 'Analyst', "
            "'Manager' without a specialization).\n"
            "- The location is too broad to benchmark pay accurately (e.g., a whole large "
            "state like 'Texas' or a whole country like 'India' without asking city vs statewide).\n"
            "Mark is_clear=True with clarifying_questions=[] when both the role specialty "
            "and a specific city/market are clear (e.g., 'Data Analyst, Bangalore' or "
            "'Senior Backend Engineer in Austin, TX').\n"
            "Use 2-letter Adzuna country codes when inferable: 'in' for India/Bangalore, "
            "'us' for US cities/states, 'gb' for UK."
        )
        try:
            structured_llm = _model().with_structured_output(IntakeAssessment)
            assessment: IntakeAssessment = structured_llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=f"Hiring request: {raw_query}"),
                ]
            )
        except Exception as exc:
            return {
                "error": f"Intake parsing failed: {exc}",
                "is_clear": False,
                "clarifying_questions": [
                    "Please clarify the exact job title (e.g., 'Software Engineer').",
                    "Please clarify the target city and country (e.g., 'Austin, TX, US').",
                ],
                "search_notes": state["search_notes"]
                + [f"Intake LLM error encountered; falling back to clarification ({exc})."],
            }

        normalized_country = _normalize_country_code(assessment.country_code, fallback="")
        request = HiringRequest(
            role=assessment.role,
            location=assessment.location,
            seniority=assessment.seniority,
            work_mode=assessment.work_mode,
            currency=assessment.currency,
            country_code=normalized_country or None,
        )

        questions = [q.strip() for q in assessment.clarifying_questions if q.strip()][:3]
        is_clear = assessment.is_clear
        if not is_clear and not questions:
            questions = [
                f"Could you specify the exact specialization for '{request.role}'?",
                f"Are you targeting a specific city within '{request.location}' or the whole area?",
            ]
        if is_clear:
            questions = []

        note = (
            f"Intake parsed role='{request.role}', location='{request.location}', "
            f"is_clear={is_clear}."
        )
        if assessment.clarity_reason:
            note += f" Reason: {assessment.clarity_reason}"

        return {
            "request": request,
            "is_clear": is_clear,
            "clarifying_questions": questions,
            "search_notes": state["search_notes"] + [note],
        }

    def clarify_node(state: AgentState) -> dict[str, Any]:
        """Pause graph execution via interrupt() and refine the request on resume."""
        questions = state.get("clarifying_questions") or [
            "Please clarify the exact job role and target city."
        ]

        # Everything above interrupt() re-runs on resume, so keep interrupt() first.
        resume_payload = interrupt(
            {
                "questions": questions,
                "raw_query": state["raw_query"],
            }
        )
        answers = _normalize_answers(resume_payload)

        qa_pairs = []
        for idx, question in enumerate(questions):
            answer = answers[idx] if idx < len(answers) else (answers[-1] if answers else "")
            qa_pairs.append(f"Q{idx + 1}: {question}\nA{idx + 1}: {answer or '(no answer)'}")
        qa_text = "\n".join(qa_pairs)

        system_prompt = (
            "You are refining a hiring request using the user's clarifying answers.\n"
            "Combine the original request and the Q&A into a concrete HiringRequest.\n"
            "Infer the 2-letter Adzuna country_code ('us', 'in', 'gb', etc.) when clear."
        )
        try:
            structured_llm = _model().with_structured_output(HiringRequest)
            refined: HiringRequest = structured_llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(
                        content=(
                            f"Original request: {state['raw_query']}\n\n"
                            f"Clarifying Q&A:\n{qa_text}"
                        )
                    ),
                ]
            )
            if refined.country_code:
                refined = refined.model_copy(
                    update={"country_code": _normalize_country_code(refined.country_code)}
                )
        except Exception as exc:
            # Graceful fallback if LLM fails during refinement.
            existing = state.get("request")
            fallback_role = answers[0] if answers else (existing.role if existing else state["raw_query"])
            fallback_loc = (
                answers[1]
                if len(answers) > 1
                else (existing.location if existing else "US")
            )
            refined = HiringRequest(role=fallback_role, location=fallback_loc)
            note = f"Clarification refinement fallback used ({exc})."
        else:
            note = f"Clarified request -> role='{refined.role}', location='{refined.location}'."

        return {
            "request": refined,
            "is_clear": True,
            "clarification_answers": answers,
            "search_notes": state["search_notes"] + [note],
        }

    def plan_search_node(state: AgentState) -> dict[str, Any]:
        """Draft a concrete SearchPlan (title variants, location, country, recency)."""
        req = state.get("request") or HiringRequest(
            role=state["raw_query"] or "Software Engineer",
            location="US",
        )
        default_country = "us"
        try:
            default_country = get_settings().adzuna_country
        except Exception:
            pass
        fallback_country = _normalize_country_code(req.country_code, fallback=default_country)

        system_prompt = (
            "You are planning an Adzuna Jobs API search.\n"
            "Produce 2 to 3 closely related title_variants (for example: "
            "['Data Analyst', 'Business Data Analyst']) so we gather enough real postings.\n"
            "Keep location concise (city or city, state). "
            "Use a valid 2-letter Adzuna country_code (e.g., 'in', 'us', 'gb')."
        )
        try:
            structured_llm = _model().with_structured_output(SearchPlan)
            plan: SearchPlan = structured_llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=f"HiringRequest JSON:\n{req.model_dump_json()}"),
                ]
            )
            fixed_country = _normalize_country_code(
                req.country_code or plan.country_code,
                fallback=fallback_country,
            )
            plan = plan.model_copy(update={"country_code": fixed_country})
        except Exception as exc:
            plan = SearchPlan(
                title_variants=[req.role],
                location=req.location,
                country_code=fallback_country,
                max_days_old=30,
                target_postings=50,
                rationale=f"Fallback plan created after planning error: {exc}",
            )

        note = (
            f"Search plan: titles={plan.title_variants}, location='{plan.location}', "
            f"country='{plan.country_code}', max_days_old={plan.max_days_old}."
        )
        return {
            "search_plan": plan,
            "search_notes": state["search_notes"] + [note],
        }

    def fetch_postings_node(state: AgentState) -> dict[str, Any]:
        """Have Gemini invoke the search_jobs @tool and collect JobPosting results."""
        plan = state.get("search_plan")
        if plan is None:
            return {
                "error": "Cannot fetch postings without a SearchPlan.",
                "search_notes": state["search_notes"] + ["Fetch skipped: missing search_plan."],
            }

        llm_with_tools = _model().bind_tools([search_jobs_tool])
        system_prompt = (
            "You are executing a job search plan using the search_jobs tool.\n"
            "Call search_jobs for up to 2 of the planned title_variants using the exact "
            "location, country_code, and max_days_old from the plan, with results_per_page=25."
        )
        user_prompt = (
            f"Execute searches for this SearchPlan:\n"
            f"- title_variants: {plan.title_variants}\n"
            f"- location: {plan.location}\n"
            f"- country_code: {plan.country_code}\n"
            f"- max_days_old: {plan.max_days_old}\n"
            f"- target_postings: {plan.target_postings}"
        )

        new_messages: list[Any] = []
        collected: list[JobPosting] = []
        notes = list(state["search_notes"])
        tool_errors: list[str] = []

        try:
            ai_msg = llm_with_tools.invoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            )
            new_messages.append(ai_msg)
            tool_calls = getattr(ai_msg, "tool_calls", None) or []
        except Exception as exc:
            tool_calls = []
            tool_errors.append(f"LLM tool-calling failed: {exc}")

        if tool_calls:
            for tc in tool_calls[:3]:
                args = tc.get("args", {})
                raw_output = search_jobs_tool.invoke(args)
                parsed = JobSearchResult.model_validate(raw_output)
                collected.extend(parsed.postings)
                if parsed.error:
                    tool_errors.append(parsed.error)
                notes.append(
                    f"Tool call search_jobs(query='{parsed.query_used}', "
                    f"location='{parsed.location_used}', country='{parsed.country_code}') "
                    f"-> {len(parsed.postings)} postings (total_available={parsed.total_available})."
                )
                tc_id = tc.get("id") or "tool_call"
                new_messages.append(
                    ToolMessage(content=json.dumps(raw_output), tool_call_id=tc_id)
                )
        else:
            # Graceful fallback so a missed tool call does not abort the run.
            notes.append("Model emitted no tool calls; running fallback search_jobs fetch.")
            fallback_result = fetch_adzuna_jobs(
                query=plan.title_variants[0],
                location=plan.location,
                country_code=plan.country_code,
                results_per_page=25,
                max_days_old=plan.max_days_old,
            )
            collected.extend(fallback_result.postings)
            if fallback_result.error:
                tool_errors.append(fallback_result.error)

        error_msg = state.get("error")
        if tool_errors and not collected:
            error_msg = "; ".join(tool_errors)
        elif tool_errors:
            notes.append(f"Partial tool warnings: {'; '.join(tool_errors)}")

        return {
            "raw_postings": state["raw_postings"] + collected,
            "messages": new_messages,
            "search_notes": notes,
            "error": error_msg,
        }

    return {
        "intake": intake_node,
        "clarify": clarify_node,
        "plan_search": plan_search_node,
        "fetch_postings": fetch_postings_node,
    }
