"""Explicit LangGraph StateGraph definition for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from talent_scout.analysis import (
    COUNTRY_DEFAULT_CURRENCY,
    aggregate_market_metrics,
    classify_confidence,
    deduplicate_postings,
    normalize_adzuna_posting,
)
from talent_scout.config import Settings
from talent_scout.llm import create_gemini_llm, invoke_structured_with_retry
from talent_scout.prompts import (
    BATCH_ANALYSIS_SYSTEM_PROMPT,
    BRIEF_WRITER_SYSTEM_PROMPT,
    CLARIFICATION_SYSTEM_PROMPT,
    RESOLVE_CLARIFICATION_SYSTEM_PROMPT,
    SEARCH_PLAN_SYSTEM_PROMPT,
    TOOL_FETCH_SYSTEM_PROMPT,
)
from talent_scout.render import render_brief_markdown
from talent_scout.schemas import (
    BatchExtraction,
    ClarificationAssessment,
    ClarificationResolution,
    MarketBrief,
    MarketBriefOutput,
    MarketMetrics,
    RunNotes,
    SearchPlan,
)
from talent_scout.state import BatchState, ScoutState
from talent_scout.tools.adzuna import search_jobs


@dataclass
class GraphDeps:
    """Optional overrides for LLM, tool binding, and settings (useful in tests)."""

    settings: Settings
    primary_llm: BaseChatModel | None = None
    fallback_llm: BaseChatModel | None = None
    jobs_tool: Any = field(default_factory=lambda: search_jobs)
    structured_invoker: Callable[..., Any] | None = None


def _invoke_structured(deps: GraphDeps, schema: Any, messages: list[Any]) -> Any:
    if deps.structured_invoker is not None:
        return deps.structured_invoker(schema, messages)
    return invoke_structured_with_retry(
        schema,
        messages,
        deps.settings,
        primary_llm=deps.primary_llm,
        fallback_llm=deps.fallback_llm,
    )


def _invoke_tool_llm_with_fallback(
    deps: GraphDeps,
    messages: list[Any],
) -> Any:
    """Invoke a tool-bound chat model with primary->fallback resilience."""
    models: list[BaseChatModel] = []
    if deps.primary_llm is not None:
        models.append(deps.primary_llm)
    else:
        models.append(create_gemini_llm(deps.settings))

    if deps.fallback_llm is not None:
        models.append(deps.fallback_llm)
    elif deps.primary_llm is None and deps.settings.gemini_fallback_model != deps.settings.gemini_model:
        models.append(create_gemini_llm(deps.settings, use_fallback=True))

    last_exc: Exception | None = None
    for model in models:
        try:
            return model.bind_tools([deps.jobs_tool]).invoke(messages)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    raise RuntimeError(f"Tool-bound LLM invocation failed: {last_exc}") from last_exc
def _normalize_resume_answers(resume_value: Any) -> list[str]:
    if isinstance(resume_value, list):
        return [str(x).strip() for x in resume_value if str(x).strip()]
    if isinstance(resume_value, dict):
        if "answers" in resume_value and isinstance(resume_value["answers"], list):
            return [str(x).strip() for x in resume_value["answers"] if str(x).strip()]
        return [f"{k}: {v}" for k, v in resume_value.items() if str(v).strip()]
    if resume_value is None:
        return []
    text = str(resume_value).strip()
    return [text] if text else []


def build_scout_graph(
    deps: GraphDeps | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Compile the Talent Market Scout LangGraph with HITL interrupt and Send batching."""
    runtime_deps = deps or GraphDeps(settings=Settings.from_env())
    saver = checkpointer if checkpointer is not None else MemorySaver()

    def intake_request(state: ScoutState) -> dict[str, Any]:
        """Validate intake fields and assess whether clarifying questions are required."""
        role = str(state.get("role") or "").strip()
        location = str(state.get("location") or "").strip()
        seniority = state.get("seniority")
        work_mode = state.get("work_mode")
        requested_currency = state.get("currency")
        raw_request = state.get("raw_request")

        user_prompt = (
            f"Role: {role or '(not specified)'}\n"
            f"Location: {location or '(not specified)'}\n"
            f"Seniority: {seniority or '(not specified)'}\n"
            f"Work mode: {work_mode or '(not specified)'}\n"
            f"Preferred currency: {requested_currency or '(not specified)'}\n"
            f"Raw request: {raw_request or '(none)'}"
        )
        assessment: ClarificationAssessment = _invoke_structured(
            runtime_deps,
            ClarificationAssessment,
            [
                SystemMessage(content=CLARIFICATION_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ],
        )

        cc = (assessment.detected_country_code or runtime_deps.settings.default_country).lower()
        if cc == "uk":
            cc = "gb"
        default_cur = COUNTRY_DEFAULT_CURRENCY.get(cc, assessment.default_currency or "USD")
        target_currency = (requested_currency or default_cur).upper()

        questions = assessment.questions[:3] if not assessment.is_clear else []
        is_clear = bool(assessment.is_clear or not questions)

        return {
            "role": role,
            "location": location,
            "is_request_clear": is_clear,
            "clarification_reasoning": assessment.reasoning,
            "clarifying_questions": questions,
            "clarifying_answers": [],
            "clarified_role": role,
            "clarified_location": location,
            "country_code": cc,
            "target_currency": target_currency,
            "retry_count": 0,
            "postings": [],
            "raw_postings_count": 0,
            "batch_observations": [],
        }

    def route_after_intake(state: ScoutState) -> str:
        """Conditional edge #1: pause for user clarification or proceed to planning."""
        if not state["is_request_clear"] and state["clarifying_questions"]:
            return "clarify_with_user"
        return "plan_search"

    def clarify_with_user(state: ScoutState) -> dict[str, Any]:
        """Pause the graph via interrupt() and resume with user answers in state."""
        resume_payload = interrupt(
            {
                "type": "clarification_needed",
                "reasoning": state["clarification_reasoning"],
                "questions": state["clarifying_questions"],
                "role": state["role"],
                "location": state["location"],
            }
        )
        answers = _normalize_resume_answers(resume_payload)

        questions = state["clarifying_questions"]
        if len(answers) == 1 and len(questions) > 1:
            qa_block = (
                "Questions asked:\n"
                + "\n".join(f"Q{idx + 1}: {q}" for idx, q in enumerate(questions))
                + f"\n\nUser combined response: {answers[0]}"
            )
        elif questions:
            qa_lines = []
            for idx, q in enumerate(questions):
                ans = answers[idx] if idx < len(answers) else "(not specified)"
                qa_lines.append(f"Q{idx + 1}: {q}\nA{idx + 1}: {ans}")
            qa_block = "\n".join(qa_lines)
        else:
            qa_block = "User provided no answers."

        resolution_prompt = (
            f"Original role: {state['role']}\n"
            f"Original location: {state['location']}\n"
            f"Seniority: {state.get('seniority') or 'unspecified'}\n"
            f"Work mode: {state.get('work_mode') or 'unspecified'}\n"
            f"Requested currency: {state.get('currency') or 'unspecified'}\n\n"
            f"Clarifying Q&A:\n{qa_block}"
        )

        resolved: ClarificationResolution = _invoke_structured(
            runtime_deps,
            ClarificationResolution,
            [
                SystemMessage(content=RESOLVE_CLARIFICATION_SYSTEM_PROMPT),
                HumanMessage(content=resolution_prompt),
            ],
        )

        cc = (resolved.country_code or state["country_code"] or "us").lower()
        if cc == "uk":
            cc = "gb"
        target_cur = (
            state.get("currency")
            or resolved.currency
            or COUNTRY_DEFAULT_CURRENCY.get(cc, state["target_currency"])
        ).upper()

        return {
            "clarifying_answers": answers,
            "clarified_role": resolved.clarified_role.strip() or state["role"],
            "clarified_location": resolved.clarified_location.strip() or state["location"],
            "seniority": resolved.seniority or state.get("seniority"),
            "work_mode": resolved.work_mode or state.get("work_mode"),
            "country_code": cc,
            "target_currency": target_cur,
            "assumptions_made": resolved.assumptions_made,
        }

    def plan_search(state: ScoutState) -> dict[str, Any]:
        """Draft a structured search plan (title variants, location, date window, target volume)."""
        prompt = (
            f"Clarified role: {state['clarified_role']}\n"
            f"Clarified location: {state['clarified_location']}\n"
            f"Country code: {state['country_code']}\n"
            f"Seniority: {state.get('seniority') or 'any'}\n"
            f"Work mode: {state.get('work_mode') or 'any'}"
        )
        plan: SearchPlan = _invoke_structured(
            runtime_deps,
            SearchPlan,
            [
                SystemMessage(content=SEARCH_PLAN_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ],
        )
        return {"search_plan": plan.model_dump()}

    def fetch_postings(state: ScoutState) -> dict[str, Any]:
        """Run a bounded tool-calling loop against the bound jobs @tool, normalize, and dedupe."""
        plan = state["search_plan"] or {}
        plan_prompt = (
            f"Execute this search plan using `search_jobs`:\n"
            f"- Title variants: {plan.get('title_variants', [state['clarified_role']])}\n"
            f"- Location: {plan.get('location_query', state['clarified_location'])!r}\n"
            f"- Country code: {plan.get('country_code', state['country_code'])}\n"
            f"- Max days old: {plan.get('date_range_days', 30)}\n"
            f"- Target postings: {plan.get('target_postings', 60)}\n"
            f"- Retry iteration: {state['retry_count']}"
        )

        messages: list[Any] = [
            SystemMessage(content=TOOL_FETCH_SYSTEM_PROMPT),
            HumanMessage(content=plan_prompt),
        ]

        new_errors: list[str] = []
        raw_results: list[dict[str, Any]] = []
        country_code = str(plan.get("country_code") or state["country_code"]).lower()
        target_currency = state["target_currency"]

        for turn in range(2):
            try:
                ai_msg = _invoke_tool_llm_with_fallback(runtime_deps, messages)
                tool_calls = getattr(ai_msg, "tool_calls", None) or []
            except Exception as exc:  # noqa: BLE001
                new_errors.append(f"Tool-calling model failed ({exc}); running direct fallback query.")
                ai_msg = None
                tool_calls = []

            if not tool_calls:
                if turn == 0:
                    variants = plan.get("title_variants") or [state["clarified_role"]]
                    fallback_args = {
                        "query": variants[0],
                        "location": plan.get("location_query", state["clarified_location"]),
                        "country": country_code,
                        "max_days_old": int(plan.get("date_range_days", 30)),
                        "results_per_page": 50,
                        "page": 1,
                    }
                    tool_calls = [{"id": "fallback-call-1", "name": "search_jobs", "args": fallback_args}]
                    if ai_msg is not None:
                        new_errors.append(
                            "Model emitted no tool calls; executed primary search_plan query directly."
                        )
                else:
                    break

            if ai_msg is not None:
                messages.append(ai_msg)

            turn_tool_messages: list[ToolMessage] = []
            for idx, tc in enumerate(tool_calls):
                args = dict(tc.get("args") or {})
                call_id = str(tc.get("id") or f"call-{turn}-{idx}")
                try:
                    raw_output = runtime_deps.jobs_tool.invoke(args)
                    parsed = json.loads(raw_output) if isinstance(raw_output, str) else raw_output
                    if parsed.get("error"):
                        new_errors.append(str(parsed["error"]))
                    for item in parsed.get("results") or []:
                        norm = normalize_adzuna_posting(
                            item,
                            country_code=str(args.get("country") or country_code),
                            target_currency=target_currency,
                        )
                        raw_results.append(norm.model_dump())
                    turn_tool_messages.append(
                        ToolMessage(
                            content=json.dumps(
                                {
                                    "returned_count": parsed.get("returned_count", 0),
                                    "total_available": parsed.get("total_available", 0),
                                    "error": parsed.get("error"),
                                }
                            ),
                            tool_call_id=call_id,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    err_msg = f"Tool execution error for args={args}: {exc}"
                    new_errors.append(err_msg)
                    turn_tool_messages.append(ToolMessage(content=err_msg, tool_call_id=call_id))

            if ai_msg is None:
                break
            messages.extend(turn_tool_messages)

        combined = [*state["postings"], *raw_results]
        deduped = deduplicate_postings(combined)

        return {
            "postings": deduped,
            "raw_postings_count": state["raw_postings_count"] + len(raw_results),
            "api_errors": new_errors,
        }

    def route_after_fetch(state: ScoutState) -> str:
        """Conditional edge #2: broaden & retry (max 2 times) if too few postings, else analyse."""
        min_needed = runtime_deps.settings.min_relevant_postings
        if (
            len(state["postings"]) < min_needed
            and state["retry_count"] < runtime_deps.settings.max_search_retries
        ):
            return "broaden_search"
        return "prepare_analysis"

    def broaden_search(state: ScoutState) -> dict[str, Any]:
        """Widen search parameters for up to 2 retries when initial results are sparse."""
        next_retry = state["retry_count"] + 1
        plan = dict(state["search_plan"] or {})
        variants = list(plan.get("title_variants") or [state["clarified_role"]])
        loc = str(plan.get("location_query") or state["clarified_location"])
        days = int(plan.get("date_range_days") or 30)

        notes: list[str] = []
        if next_retry == 1:
            # Retry 1: expand date window and strip seniority modifiers for broader recall
            new_days = max(days, 90)
            stripped = state["clarified_role"]
            for prefix in ("Senior ", "Sr. ", "Junior ", "Jr. ", "Lead ", "Staff ", "Principal "):
                if stripped.lower().startswith(prefix.lower()):
                    stripped = stripped[len(prefix):].strip()
            if stripped and stripped not in variants:
                variants.insert(0, stripped)
            plan["title_variants"] = variants[:4]
            plan["date_range_days"] = new_days
            plan["target_postings"] = max(int(plan.get("target_postings") or 60), 80)
            notes.append(
                f"Retry 1: found {len(state['postings'])} postings (< {runtime_deps.settings.min_relevant_postings}); "
                f"widened date range to {new_days} days and broadened title variants to {plan['title_variants']}."
            )
        else:
            # Retry 2: widen geography (city -> region/country) and extend date range to 180 days
            new_days = max(days, 180)
            if "," in loc:
                broad_loc = loc.split(",")[-1].strip()
            else:
                broad_loc = ""
            plan["location_query"] = broad_loc
            plan["date_range_days"] = new_days
            notes.append(
                f"Retry 2: still only {len(state['postings'])} postings; widened location from "
                f"{loc!r} to {broad_loc or 'nationwide'!r} and date range to {new_days} days."
            )

        return {
            "retry_count": next_retry,
            "search_plan": plan,
            "broadening_notes": notes,
        }

    def prepare_analysis(state: ScoutState) -> dict[str, Any]:
        """Gate node before fanning out batch analysis with Send()."""
        return {}

    def dispatch_batches(state: ScoutState) -> list[Send] | str:
        """Fan out postings into parallel batches via LangGraph's Send() API."""
        postings = state["postings"]
        if not postings:
            return "merge_analyses"

        batch_size = runtime_deps.settings.batch_size
        # Cap total analysed postings at 300 (6 batches of 50) to keep latency/cost bounded
        capped = postings[:300]
        num_batches = math.ceil(len(capped) / batch_size)
        sends: list[Send] = []
        for idx in range(num_batches):
            chunk = capped[idx * batch_size : (idx + 1) * batch_size]
            payload: BatchState = {
                "batch_index": idx,
                "batch_postings": chunk,
                "clarified_role": state["clarified_role"],
                "clarified_location": state["clarified_location"],
                "seniority": state.get("seniority"),
            }
            sends.append(Send("analyse_batch", payload))
        return sends

    def analyse_batch(state: BatchState) -> dict[str, Any]:
        """Worker node executed in parallel per batch to filter relevance and extract skills."""
        compact_rows = []
        for p in state["batch_postings"]:
            compact_rows.append(
                {
                    "posting_id": p["posting_id"],
                    "title": p["title"],
                    "company": p["company"],
                    "location": p["location"],
                    "description": (p.get("description") or "")[:550],
                }
            )

        prompt = (
            f"Target role: {state['clarified_role']}\n"
            f"Target location: {state['clarified_location']}\n"
            f"Target seniority: {state.get('seniority') or 'any'}\n"
            f"Batch index: {state['batch_index']}\n"
            f"Postings ({len(compact_rows)}):\n{json.dumps(compact_rows, indent=1)}"
        )

        try:
            extraction: BatchExtraction = _invoke_structured(
                runtime_deps,
                BatchExtraction,
                [
                    SystemMessage(content=BATCH_ANALYSIS_SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ],
            )
            extraction.batch_index = state["batch_index"]
        except Exception as exc:  # noqa: BLE001
            extraction = BatchExtraction(
                batch_index=state["batch_index"],
                postings=[],
                notable_observations=[],
                batch_error=str(exc),
            )
        return {"batch_analyses": [extraction.model_dump()]}

    def merge_analyses(state: ScoutState) -> dict[str, Any]:
        """Merge parallel BatchExtraction results with deterministic posting statistics."""
        extractions = [BatchExtraction.model_validate(item) for item in state["batch_analyses"]]
        metrics, caveats = aggregate_market_metrics(
            deduped_postings=state["postings"],
            raw_count=state["raw_postings_count"],
            batch_extractions=extractions,
            target_currency=state["target_currency"],
        )

        observations: list[str] = []
        for ext in sorted(extractions, key=lambda x: x.batch_index):
            observations.extend(ext.notable_observations)

        if state["api_errors"]:
            caveats.append(
                f"Encountered {len(state['api_errors'])} API/tool warning(s): "
                + "; ".join(state["api_errors"][:2])
            )
        if metrics.total_relevant < runtime_deps.settings.min_relevant_postings:
            caveats.append(
                f"Sample size is small ({metrics.total_relevant} relevant postings after "
                f"{state['retry_count']} broadening retries); treat insights as directional."
            )
        if len(state["postings"]) > 300:
            caveats.append(
                f"Fetched {len(state['postings'])} deduplicated postings; analysed the first 300 in 6 batches."
            )

        return {
            "market_metrics": metrics.model_dump(),
            "batch_observations": observations[:10],
            "data_caveats": caveats,
        }

    def write_brief(state: ScoutState) -> dict[str, Any]:
        """Generate the final Pydantic MarketBrief and render Markdown output."""
        metrics = MarketMetrics.model_validate(state["market_metrics"] or {})
        run_notes = RunNotes(
            questions_asked=state["clarifying_questions"],
            answers_given=state["clarifying_answers"],
            postings_fetched=state["raw_postings_count"],
            postings_deduped=len(state["postings"]),
            postings_analysed=metrics.total_relevant,
            search_retries_used=state["retry_count"],
            broadening_notes=state["broadening_notes"],
            assumptions_made=state["assumptions_made"],
            data_caveats=state.get("data_caveats", []),
        )

        prompt = (
            f"Target role: {state['clarified_role']}\n"
            f"Target location: {state['clarified_location']}\n"
            f"Seniority: {state.get('seniority') or 'any'}\n"
            f"Work mode: {state.get('work_mode') or 'any'}\n\n"
            f"Verified MarketMetrics JSON:\n{metrics.model_dump_json(indent=2)}\n\n"
            f"Batch observations:\n{json.dumps(state['batch_observations'], indent=2)}\n\n"
            f"RunNotes context:\n{run_notes.model_dump_json(indent=2)}"
        )

        draft: MarketBriefOutput = _invoke_structured(
            runtime_deps,
            MarketBriefOutput,
            [
                SystemMessage(content=BRIEF_WRITER_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ],
        )

        # Enforce strict traceability: cap supporting_postings by true sample size per dimension
        for ins in draft.insights:
            if metrics.total_relevant == 0:
                ins.supporting_postings = 0
                ins.confidence = "Low"  # type: ignore[assignment]
            elif ins.dimension == "compensation":
                comp_cap = metrics.salary_sample_count
                ins.supporting_postings = max(0, min(ins.supporting_postings, comp_cap))
                ins.confidence = classify_confidence(ins.supporting_postings, is_compensation=True)  # type: ignore[assignment]
            else:
                ins.supporting_postings = max(0, min(ins.supporting_postings, metrics.total_relevant))
                ins.confidence = classify_confidence(ins.supporting_postings, is_compensation=False)  # type: ignore[assignment]

        final_brief = MarketBrief(
            role=state["clarified_role"],
            location=state["clarified_location"],
            summary=draft.summary,
            insights=draft.insights,
            recommendations=draft.recommendations,
            hiring_outlook=draft.hiring_outlook,
            run_notes=run_notes,
            metrics=metrics,
        )

        md = render_brief_markdown(final_brief)
        return {
            "market_brief": final_brief.model_dump(mode="json"),
            "brief_markdown": md,
        }

    # --- Wire the explicit StateGraph ---
    builder = StateGraph(ScoutState)
    builder.add_node("intake_request", intake_request)
    builder.add_node("clarify_with_user", clarify_with_user)
    builder.add_node("plan_search", plan_search)
    builder.add_node("fetch_postings", fetch_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("prepare_analysis", prepare_analysis)
    builder.add_node("analyse_batch", analyse_batch)
    builder.add_node("merge_analyses", merge_analyses)
    builder.add_node("write_brief", write_brief)

    builder.add_edge(START, "intake_request")
    builder.add_conditional_edges(
        "intake_request",
        route_after_intake,
        {
            "clarify_with_user": "clarify_with_user",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify_with_user", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {
            "broaden_search": "broaden_search",
            "prepare_analysis": "prepare_analysis",
        },
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_conditional_edges(
        "prepare_analysis",
        dispatch_batches,
        ["analyse_batch", "merge_analyses"],
    )
    builder.add_edge("analyse_batch", "merge_analyses")
    builder.add_edge("merge_analyses", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=saver)
