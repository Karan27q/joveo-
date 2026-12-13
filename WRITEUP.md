# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture: Graph & Typed State Design

The agent is built as an explicit LangGraph `StateGraph` backed by two typed schemas in [state.py](src/talent_scout/state.py):

- **`ScoutState`** tracks the entire lifecycle across five stages: intake (`role`, `location`, `seniority`, `work_mode`, `currency`), HITL clarification (`is_request_clear`, `clarifying_questions`, `clarifying_answers`, `clarified_role`, `clarified_location`, `country_code`, `target_currency`, `assumptions_made`), search execution (`search_plan`, `retry_count`, `broadening_notes`, `postings`, `raw_postings_count`, `api_errors`), parallel batch analysis (`batch_analyses` with an `operator.add` reducer, `market_metrics`, `batch_observations`, `data_caveats`), and final deliverables (`market_brief`, `brief_markdown`).
- **`BatchState`** is the compact payload passed to each parallel `analyse_batch` worker via LangGraph's `Send()` API.

Two design principles drove this structure:
1. **Explicit graph routing over an opaque ReAct loop**: Two conditional edges—`route_after_intake` (clarify vs. plan) and `route_after_fetch` (broaden & retry up to 2 times vs. analyse)—make control flow inspectable, testable, and bounded.
2. **Separation of LLM reasoning from deterministic math**: The LLM decides clarification need, drafts search plans, selects `@tool search_jobs` parameters, filters posting relevance, and canonicalizes skills from unstructured text in parallel 50-posting batches. All deduplication, salary period/currency normalization, percentiles (`p25`, `median`, `p75`), disclosure rates, and confidence-tag enforcement run deterministically in Python ([analysis.py](src/talent_scout/analysis.py)) so every number in the final Pydantic `MarketBrief` traces directly back to fetched postings.

## 2. Human-in-the-Loop Pause & Resume

When `intake_request` flags a request as ambiguous (`is_request_clear = False`, e.g., `"Engineer, Texas"`), `route_after_intake` routes to `clarify_with_user`. That node calls LangGraph's `interrupt(...)` with the reasoning and 1–3 targeted questions, checkpointing the exact graph state under `thread_id` in `MemorySaver`.

Both the CLI (`run_cli`) and the FastAPI web backend (`/api/runs` + `/api/runs/{thread_id}/resume`) inspect `__interrupt__`, render the questions, and resume the paused execution on the exact same `thread_id` via `Command(resume=answers)`. Inside `clarify_with_user`, `ClarificationResolution` merges the user's answers into concrete search parameters. If the user gives a vague answer (e.g., `"any"` or `"not sure"`), the node picks a sensible default and records the choice in `assumptions_made` rather than trapping the user in a clarification loop.

## 3. Failure Modes & Honest Limitations

- **Truncated job descriptions**: Adzuna's search endpoint returns ~500-character description snippets rather than full postings, which can undercount secondary skills that appear later in a JD.
- **Pay-disclosure skew & predicted salaries**: Many postings omit salary or rely on Adzuna's `salary_is_predicted` estimate. Excluding predicted salaries improves accuracy but can leave small samples (`< 5` disclosed postings), forcing `Low` confidence on compensation.
- **Heuristic salary period detection**: When an employer posts a number without `"per hour"` or `"per month"` text, distinguishing monthly vs. annual pay (especially across currencies like INR vs. USD) relies on threshold heuristics that can occasionally misclassify edge values.
- **Ephemeral checkpoints**: `MemorySaver` loses paused thread state if the FastAPI process restarts.

## 4. What's Next With More Time

1. **Persistent checkpointer & LangGraph `Store`**: Swap `MemorySaver` for `SqliteSaver`/`PostgresSaver` and add a `Store` to remember each CSM's preferred currency, seniority defaults, and past client briefs across threads.
2. **Search-plan approval interrupt**: Add an optional second `interrupt()` after `plan_search` so power users can tweak title variants before hitting the API.
3. **Live FX & multi-source job connectors**: Replace static FX rates with a daily rate lookup and pair Adzuna with additional regional job APIs to reduce single-provider blind spots.
4. **Automated brief evaluation**: Build a regression suite checking numerical consistency between `MarketMetrics` and narrative claims across golden queries.
