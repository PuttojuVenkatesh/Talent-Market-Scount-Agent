"""Terminal CLI runner for the Talent Market Scout AI Agent."""

import argparse
import uuid
from typing import Any

from langgraph.types import Command

from src.config import get_settings
from src.graph.workflow import build_graph
from src.state import create_initial_state


def _prompt_answers(questions: list[str]) -> list[str]:
    """Ask each clarifying question in the terminal and collect user replies."""
    print("\n--- Clarification Needed ---")
    answers: list[str] = []
    for idx, question in enumerate(questions, start=1):
        print(f"  {idx}. {question}")
        reply = input(f"  Your answer {idx}: ").strip()
        answers.append(reply or "No preference")
    return answers


def _print_summary(thread_id: str, result: dict[str, Any]) -> None:
    """Display the end-of-run Phase 3 skeleton summary in the terminal."""
    print("\n" + "=" * 60)
    print(f"Run Complete (thread_id={thread_id})")
    print("=" * 60)

    req = result.get("request")
    if req is not None:
        print(
            f"Parsed Request : role='{req.role}', location='{req.location}', "
            f"country='{req.country_code}', work_mode='{req.work_mode}'"
        )

    questions = result.get("clarifying_questions") or []
    answers = result.get("clarification_answers") or []
    if questions:
        print("\nClarification Q&A:")
        for idx, q in enumerate(questions):
            a = answers[idx] if idx < len(answers) else ""
            print(f"  Q{idx + 1}: {q}")
            print(f"  A{idx + 1}: {a}")

    plan = result.get("search_plan")
    if plan is not None:
        print(
            f"\nSearch Plan    : titles={plan.title_variants}, "
            f"location='{plan.location}', country='{plan.country_code}', "
            f"max_days_old={plan.max_days_old}"
        )

    postings = result.get("raw_postings") or []
    print(f"\nPostings Fetched: {len(postings)}")
    for idx, job in enumerate(postings[:5], start=1):
        salary_str = "not disclosed"
        if job.salary_min is not None or job.salary_max is not None:
            salary_str = f"{job.salary_min}-{job.salary_max} {job.currency}"
        print(f"  {idx}. {job.title} | {job.company} | {job.location} | {salary_str}")

    if result.get("error"):
        print(f"\nWarning / Error: {result['error']}")

    notes = result.get("search_notes") or []
    if notes:
        print("\nExecution Trace:")
        for note in notes:
            print(f"  - {note}")


def run_cli(initial_query: str | None = None) -> None:
    """Run one interactive Talent Market Scout session in the terminal."""
    try:
        get_settings()
    except Exception as exc:
        print(f"Configuration error: {exc}")
        print("Ensure your .env file has valid GEMINI_API_KEY, ADZUNA_APP_ID, and ADZUNA_APP_KEY.")
        raise SystemExit(1)

    raw_query = (
        initial_query
        if initial_query is not None
        else input("Enter hiring request (e.g., 'Data Analyst, Bangalore' or 'Engineer, Texas'): ")
    ).strip()

    if not raw_query:
        print("Hiring request cannot be empty.")
        raise SystemExit(1)

    thread_id = uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": thread_id}}
    graph = build_graph()

    print(f"\nStarting agent run (thread_id={thread_id})...")
    result = graph.invoke(create_initial_state(raw_query), config=config)

    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        questions = payload.get("questions") or ["Please clarify your hiring request:"]
        answers = _prompt_answers(questions)
        print("\nResuming graph from checkpoint...")
        result = graph.invoke(Command(resume=answers), config=config)

    _print_summary(thread_id, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Talent Market Scout AI Agent in terminal.")
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Optional hiring request string (e.g., 'Data Analyst, Bangalore').",
    )
    args = parser.parse_args()
    run_cli(initial_query=args.query)
