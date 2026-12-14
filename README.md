<<<<<<< HEAD
# Talent Market Scout AI Agent

A human-in-the-loop AI agent built with **LangGraph**, **LangChain**, **Google Gemini**, and the **Adzuna Jobs API**. Given a hiring request (role, location, optional details), it clarifies ambiguities when needed, fetches real job postings, runs deterministic salary/skill analysis, and produces an evidence-backed market brief in JSON and Markdown.

---

## 1. Architecture & 3-Part Roadmap

### High-Level Workflow (Mental Model)
```text
[User Request]
      |
      v
[1. Intake Request] ---> [2. Request Clear?] --(No)--> [Pause via interrupt()]
                                |                              |
                              (Yes)                  [User answers 1-3 Qs]
                                |                              |
                                v                              v
                        [3. Plan Search] <---- Command(resume=answers)
                                |
                                v
                        [4. Fetch Postings (@tool -> Adzuna API + Dedupe)]
                                |
                                v
                        [5. Enough Postings?] --(Too few, retries < 2)--> [Broaden Search]
                                |                                                |
                         (Yes or retries == 2) <---------------------------------+
                                |
                                v
                        [6. Analyse Market (Deterministic Math + Batched LLM)]
                                |
                                v
                        [7. Structured Market Brief (Pydantic -> JSON & Markdown)]
```

### Build Plan (Terminal-First, UI Last)
- **Part 1 — Foundations & End-to-End Skeleton**
  - **Phase 1:** Project setup, virtual environment, secret safety, and typed configuration (`src/config.py`).
  - **Phase 2:** Typed `AgentState`, Pydantic schemas, and the real Adzuna Jobs `@tool`.
  - **Phase 3:** Core `StateGraph`, `MemorySaver` checkpointer, `interrupt()` / `Command(resume=...)` pause-and-resume CLI.
- **Part 2 — Reliability, Retry Loop & Deterministic Analysis**
  - **Phase 4:** Posting deduplication and conditional broadening loop (max 2 retries).
  - **Phase 5:** Deterministic salary normalization/statistics + batched skill extraction (>200 postings safe).
- **Part 3 — Structured Market Brief, Edge Cases & Deliverables**
  - **Phase 6:** Pydantic market brief + confidence tags + hiring outlook + JSON/Markdown export.
  - **Phase 7:** Edge-case handling, full test suite, 2 saved runs in `samples/`, and 1-page architecture write-up.
- **Part 4 (Final Step After Terminal Agent Works):** FastAPI backend + minimal React UI with pause/resume support.

---

## 2. What We Installed (`requirements.txt`) & Why

| Package | What It Does | Why This, Not That (Comparison) |
| :--- | :--- | :--- |
| **`langgraph`** | Orchestrates our agent as an explicit state machine (`StateGraph`) with nodes, conditional edges, `interrupt()`, and `MemorySaver` checkpoints. | **vs. plain Python `while` loops:** Plain loops become spaghetti code when you need pause/resume mid-run.<br>**vs. CrewAI / AutoGen:** Those focus on multi-agent roleplay; LangGraph gives exact deterministic routing and first-class `interrupt()`/`Command(resume=...)` control. |
| **`langchain` & `langchain-google-genai`** | Standardizes chat model calls, `@tool` binding, and `.with_structured_output(...)` with Google Gemini. | **vs. raw `google-genai` HTTP calls:** LangChain gives `@tool` decorators and unified structured output that plug straight into LangGraph.<br>**vs. OpenAI / Anthropic:** Gemini (`gemini-2.5-flash`) is fast, generous for development/free-tier learning, and supports native tool calling + structured schemas. |
| **`pydantic`** | Validates data shapes (job postings, search plans, market briefs) using Python type hints at runtime. | **vs. plain `dict` or `@dataclass`:** Plain dicts fail silently on typos (`"salry"` vs `"salary"`). Dataclasses don't coerce types or validate ranges automatically. Pydantic guarantees schema integrity and exports cleanly to JSON. |
| **`pydantic-settings`** | Subclasses Pydantic `BaseModel` to read environment variables and `.env` files automatically with type validation. | **vs. raw `os.getenv()`:** `os.getenv("KEY")` returns `None` if missing and crashes later mid-run. `pydantic-settings` fails immediately at startup with exact error messages. |
| **`python-dotenv`** | Loads `KEY=value` pairs from a local `.env` file into the process environment. | **vs. setting OS env vars manually every terminal session:** `.env` keeps local config per-project while `.gitignore` keeps secrets off GitHub. |
| **`httpx`** | Modern HTTP client used to call the Adzuna REST API with explicit timeouts and clean status-code error handling. | **vs. `urllib`:** `urllib` is verbose and awkward for timeouts/JSON.<br>**vs. `requests`:** `httpx` has a cleaner API, strict timeout defaults, and native `async` support for when we add FastAPI later. |
| **`pytest`** | Automated testing framework (`pytest -v`) to verify success cases and failure/edge cases. | **vs. built-in `unittest`:** `unittest` requires boilerplate classes (`self.assertEqual`). `pytest` uses clean functions, `assert`, and `monkeypatch` for mocking env/APIs cleanly. |

---

## 3. Learning & Revision Notes (Built Phase by Phase)

### Phase 1: Project Setup & Configuration Foundations

#### Why We Built Phase 1 First
Before writing prompts or graph nodes, every production AI project needs:
1. **Environment isolation (`.venv`)** so packages installed here never conflict with other Python projects on your machine.
2. **Secret protection (`.gitignore`, `.env.example`, `.env`)** so your real API keys and private files (`*.pdf`) are never pushed to GitHub.
3. **Fail-fast configuration (`src/config.py`)** so missing, blank, or placeholder API keys are caught in <1 second at startup.

#### Files Created in Phase 1 & How They Communicate
```text
.env (your real secret keys - NOT in Git)
  |
  v  read by pydantic-settings
src/config.py (Settings class + get_settings())
  |
  +---> imported by future modules (Adzuna @tool, Gemini LLM client, Graph nodes)
  |
tests/test_config.py (uses pytest + monkeypatch to test valid & invalid configs safely)
```

- **`.gitignore`**: Tells Git which files/folders must NEVER be tracked (`.venv/`, `.env`, `__pycache__/`, `.pytest_cache/`, `*.pdf`).
- **`.env.example`**: A safe template committed to Git so anyone cloning the repo knows which environment variables to supply.
- **`requirements.txt`**: Lists the Python libraries needed by the project.
- **`src/__init__.py` & `tests/__init__.py`**: Marks `src` and `tests` as Python packages so imports like `from src.config import Settings` work reliably.
- **`src/config.py`**: Defines `Settings` and `get_settings()` to load, validate, and cache configuration.
- **`tests/test_config.py`**: Verifies 4 test cases (1 success case + 3 failure cases) without needing real API keys.

#### Keyword & Code Reference (`src/config.py` & `tests/test_config.py`)

| Keyword / Symbol | What It Means & Why We Used It |
| :--- | :--- |
| **`BaseSettings`** | From `pydantic_settings`. Unlike `BaseModel`, it automatically searches OS environment variables and `.env` for matching field names (case-insensitive: `gemini_api_key` matches `GEMINI_API_KEY`). |
| **`SettingsConfigDict`** | Configures `BaseSettings`: `env_file=".env"` tells it where the file lives; `extra="ignore"` ignores unrelated OS variables (like `PATH` or `USERPROFILE`). |
| **`Field(..., description=...)`** | The ellipsis `...` marks a field as **required** (no default). Numeric bounds like `gt=0, le=60` prevent invalid timeouts like `0` or `-5` seconds. |
| **`SecretStr`** | Wraps sensitive keys so `print(settings)` or crash logs show `SecretStr('**********')` instead of leaking your raw key. Call `.get_secret_value()` only when passing the key to Gemini or Adzuna. |
| **`@field_validator(...)`** | Runs custom Python validation right after Pydantic parses a field. We use it to reject blank strings, untouched `.env.example` placeholders, and invalid 2-letter country codes. |
| **`@lru_cache(maxsize=1)`** | Caches `get_settings()` so `.env` is read and validated **once**, and every module reuses the same `Settings` object. |
| **`monkeypatch` (`pytest`)** | Temporarily sets or deletes environment variables **only inside memory for that single test**, then restores everything automatically afterward. |
| **`Settings(_env_file=None)`** | Tells `pydantic-settings` to skip reading any `.env` file on disk during unit tests so tests are 100% deterministic. |

#### Where Do the API Keys Come From? (Tests vs. Real Runs)
1. **Inside `tests/test_config.py` (Unit Tests):**
   - No real keys are used! `monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")` injects temporary fake strings in memory so we can prove `Settings` parses and validates correctly without touching real APIs.
2. **When You Run the Real Agent (`python -m src.config` and `main.py`):**
   - **You must provide your own keys** in a local `.env` file (created from `.env.example`):
     - **`GEMINI_API_KEY`**: Get a free key from Google AI Studio -> `https://aistudio.google.com/apikey`
     - **`ADZUNA_APP_ID` & `ADZUNA_APP_KEY`**: Register for a free developer account at Adzuna Developer -> `https://developer.adzuna.com/` (you get both an App ID and an App Key).

---

### Phase 2: Graph State, Pydantic Schemas & Adzuna Jobs `@tool`

#### Why We Built Phase 2 Before the LangGraph Workflow
An agent graph is only as clean as the **data flowing through it**. Before creating nodes or prompts, we define:
1. **Strict contracts (`src/schemas.py`)**: Every hiring request, search plan, and job posting has exact validated fields—so messy external JSON from Adzuna is cleaned once at the boundary, not inside every downstream node.
2. **Typed graph memory (`src/state.py`)**: LangGraph passes one shared `AgentState` dictionary from node to node. Defining every field upfront ensures we can explain the state field-by-field and resume paused runs cleanly.
3. **A resilient external tool (`src/tools/jobs_api.py`)**: Wraps Adzuna HTTP calls with timeouts, error handling (401/403/429/timeout), HTML stripping, and a LangChain `@tool` interface so Gemini can call it safely.

#### Files Created in Phase 2 & How They Communicate
```text
src/config.py (get_settings: API keys & timeout)
  |
  v
src/tools/jobs_api.py
  |-- fetch_adzuna_jobs(...) ---> calls Adzuna REST API via httpx.Client
  |                               returns typed JobSearchResult (from src/schemas.py)
  |-- search_jobs_tool (@tool) -> LangChain wrapper for Gemini tool calling (returns dict)
  |
src/schemas.py (HiringRequest, SearchPlan, JobPosting, JobSearchResult)
  |
  v
src/state.py (AgentState TypedDict + create_initial_state)
  |
  v
tests/test_jobs_api.py (uses httpx.MockTransport to simulate HTTP 200, 429, 401, & timeout)
```

#### Why This, Not That (Phase 2 Design Comparisons)

| Choice We Made | Alternative Rejected | Why Our Choice Is Better |
| :--- | :--- | :--- |
| **`TypedDict` for `AgentState` + Pydantic models inside** | Plain untyped `dict` | LangGraph natively validates/merges `TypedDict` keys and supports reducers (`add_messages`), while nested Pydantic models (`HiringRequest`, `JobPosting`) give strict runtime validation. |
| **Separate `fetch_adzuna_jobs()` + `@tool search_jobs_tool()`** | Putting HTTP logic directly inside `@tool` | Keeps business logic easy to unit-test with `httpx.Client` dependency injection while giving LangChain/Gemini a clean `@tool` wrapper with an explicit `args_schema`. |
| **Graceful `JobSearchResult(error=...)` return** | Raising uncaught `HTTPException` on 429/timeout | If Adzuna times out or rate-limits on retry #2, the graph must stay alive and explain the gap in the brief rather than crashing the terminal run. |
| **`httpx.MockTransport` in unit tests** | Calling live Adzuna inside `pytest` | Live API tests are slow, burn quota, and cannot reliably trigger HTTP `429` or `ReadTimeout`. `MockTransport` tests real `httpx` parsing/error code paths offline without inventing fake production data. |

#### Keyword & Code Reference (Phase 2)

| Keyword / Symbol | What It Means & Why We Used It |
| :--- | :--- |
| **`Literal[...]`** | Restricts a string field to exact allowed choices (e.g., `WorkMode = Literal["remote", "onsite", "hybrid", "any"]`). |
| **`TypedDict`** | Defines a dictionary with fixed key names and value types (`AgentState`) for LangGraph. |
| **`Annotated[list[AnyMessage], add_messages]`** | A LangGraph **reducer**: instead of overwriting `messages` when a node returns `{"messages": [new_msg]}`, `add_messages` **appends** new messages to history. |
| **`httpx.Client(timeout=...)`** | Context-managed HTTP client (`with httpx.Client(...) as client:`) that guarantees sockets close cleanly and never hang indefinitely. |
| **`response.raise_for_status()`** | Converts HTTP 4xx/5xx responses into `httpx.HTTPStatusError` so our `except` block catches `401`, `403`, and `429` consistently. |
| **`@tool("search_jobs", args_schema=SearchJobsInput)`** | LangChain decorator converting a Python function + Pydantic input schema into a tool definition Gemini can understand and call. |
| **`model_dump()`** | Pydantic v2 method converting a `BaseModel` instance into a plain JSON-serializable Python `dict`. |
| **`httpx.MockTransport`** | Built-in `httpx` test helper that intercepts outgoing requests inside `pytest` and returns controlled HTTP responses or exceptions. |

---

### Phase 3: Core LangGraph `StateGraph`, Gemini & Human-in-the-Loop (`interrupt()`)

#### Why We Built Phase 3 (The End-to-End Skeleton)
Now that we have typed config (Phase 1) and typed state + `@tool` (Phase 2), Phase 3 wires the **brain and control flow**:
1. **Explicit state machine (`StateGraph`)** so routing decisions (`clarify` vs `plan_search`) live in the graph structure—not hidden inside a prompt.
2. **True pause & resume (`interrupt()` + `Command(resume=...)` + `MemorySaver`)** so ambiguous requests like `"Engineer, Texas"` pause execution, ask 1–3 targeted questions in the terminal, and resume on the exact same `thread_id`.
3. **LLM structured output & tool calling (`src/llm.py` + `nodes.py`)** so Gemini extracts `HiringRequest`/`SearchPlan` cleanly and decides how to invoke `search_jobs`.

#### Phase 3 Flow & How Files Communicate
```text
main.py (CLI: generates thread_id, handles __interrupt__ loop, sends Command(resume=...))
  |
  v
src/graph/workflow.py (build_graph: compiles StateGraph + MemorySaver)
  |-- START -> intake_node (Gemini .with_structured_output(IntakeAssessment))
  |-- conditional edge: src/graph/edges.py::route_after_intake
  |      |-- "clarify" -----> clarify_node (interrupt() -> Command(resume) -> HiringRequest)
  |      |-- "plan_search" -> plan_search_node (Gemini .with_structured_output(SearchPlan))
  |-- plan_search -> fetch_postings_node (Gemini .bind_tools([search_jobs_tool]) -> Adzuna API)
  |-- fetch_postings -> END (Phase 4 will insert deduplication & broadening retries here)
```

#### Why This, Not That (Phase 3 Design Comparisons)

| Choice We Made | Alternative Rejected | Why Our Choice Is Better |
| :--- | :--- | :--- |
| **`interrupt()` + `MemorySaver` + `Command(resume=...)`** | Calling Python `input()` directly inside a node | `input()` inside a node breaks when you move to FastAPI/React later because a web server cannot block on terminal stdin. `interrupt()` freezes graph state cleanly in a checkpointer so **both** terminal CLI and future FastAPI/React resume the exact same graph. |
| **Putting `interrupt()` at the very top of `clarify_node`** | Running an LLM call before `interrupt()` inside `clarify_node` | When LangGraph resumes a paused node, it **re-runs that node from its first line**. Putting `interrupt()` first ensures we never pay for or repeat an LLM call twice. |
| **`make_nodes(llm=None)` dependency injection** | Hardcoding `ChatGoogleGenerativeAI()` inside every node | Lets production use real Gemini (`get_chat_model()`) while `tests/test_graph.py` injects a deterministic `FakeChatModel` to test both pause/resume branches offline in milliseconds. |
| **`with_structured_output(PydanticModel)`** | Asking Gemini for JSON in text and parsing with `json.loads()` | Free-text JSON often breaks with markdown fences (` ```json `) or missing keys. Structured output constrains Gemini to match our exact Pydantic fields. |

#### Keyword & Code Reference (Phase 3)

| Keyword / Symbol | What It Means & Why We Used It |
| :--- | :--- |
| **`StateGraph(AgentState)`** | LangGraph graph builder parameterized by our `TypedDict` state schema. |
| **`add_conditional_edges(source, router_fn, mapping)`** | Calls `route_after_intake(state)` after `intake` and follows whichever next node key (`"clarify"` or `"plan_search"`) it returns. |
| **`MemorySaver()`** | In-memory LangGraph checkpointer that saves a snapshot of `AgentState` at every step, keyed by `thread_id`. |
| **`config={"configurable": {"thread_id": ...}}`** | Tells LangGraph which conversation/run checkpoint to save to and resume from. |
| **`interrupt(payload)`** | Pauses the graph mid-run, saves state to the checkpointer, and surfaces `payload` to the caller under `result["__interrupt__"]`. |
| **`Command(resume=answers)`** | Passed to `graph.invoke(...)` with the **same `thread_id`** to inject `answers` as the return value of `interrupt()` and continue execution. |
| **`llm.bind_tools([search_jobs_tool])`** | Attaches the Adzuna tool schema to Gemini so the model returns structured `ai_msg.tool_calls` instead of plain text. |
| **`ToolMessage(..., tool_call_id=...)`** | Standard LangChain message recording the tool's JSON output matched to the exact `tool_call["id"]` Gemini requested. |

---

## 4. Setup & Verification (Phases 1–3)

```powershell
# 1. Create and activate the virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run automated unit tests (uses fake monkeypatched keys; always safe to run)
pytest -v

# 4. Test FAILURE case (if .env does not exist yet, exits with clear error)
python -m src.config

# 5. Create your .env file and paste your real Gemini + Adzuna keys
Copy-Item .env.example .env
notepad .env

# 6. Test SUCCESS case (with real keys saved in .env)
python -m src.config

# 7. Phase 2 live Adzuna API smoke test (fetches 3 real postings)
python -m src.tools.jobs_api

# 8. Phase 3 interactive terminal runs (clear vs ambiguous HITL pause/resume)
python main.py --query "Data Analyst, Bangalore"
python main.py --query "Engineer, Texas"
```
=======
# Talent-Market-Scount-Agent
>>>>>>> 2ab200b97975bfb35f15833b2780c99508c7af24
