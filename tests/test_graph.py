"""Integration tests for the LangGraph workflow, HITL interrupt/resume, retries, and Send batching."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command

from talent_scout.config import Settings
from talent_scout.graph import GraphDeps, build_scout_graph
from talent_scout.schemas import (
    BatchExtraction,
    BriefInsight,
    BriefRecommendations,
    ClarificationAssessment,
    ClarificationResolution,
    HiringOutlook,
    MarketBriefOutput,
    PostingSkillAnalysis,
    SalaryBand,
    SearchPlan,
)


class FakeToolLLM:
    """Minimal chat model stub implementing bind_tools() and invoke()."""

    def __init__(self, calls_per_invoke: list[dict[str, Any]] | None = None) -> None:
        self._calls = calls_per_invoke

    def bind_tools(self, tools: list[Any]) -> "FakeToolLLM":
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        if any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(content="Fetched sufficient postings.", tool_calls=[])
        calls = self._calls or [
            {
                "id": "call-1",
                "name": "search_jobs",
                "args": {
                    "query": "Data Analyst",
                    "location": "Bangalore",
                    "country": "in",
                    "max_days_old": 30,
                    "results_per_page": 50,
                    "page": 1,
                },
            }
        ]
        return AIMessage(content="", tool_calls=calls)


def _make_fake_postings(count: int, prefix: str = "job", with_salary: bool = True) -> list[dict[str, Any]]:
    rows = []
    for i in range(count):
        rows.append(
            {
                "id": f"{prefix}-{i}",
                "title": f"Data Analyst #{i}",
                "company": {"display_name": f"Company {i % 4}"},
                "location": {"display_name": "Bangalore"},
                "created": "2026-12-11T09:00:00Z",
                "description": "Looking for SQL, Python, and Power BI experience.",
                "salary_min": 900000 + i * 5000 if with_salary else None,
                "salary_max": 1100000 + i * 5000 if with_salary else None,
                "salary_is_predicted": "0",
                "redirect_url": f"https://example.com/jobs/{prefix}-{i}",
            }
        )
    return rows


def _make_structured_invoker(
    *,
    is_clear: bool,
    questions: list[str] | None = None,
    batch_tracker: list[int] | None = None,
) -> Any:
    def invoker(schema: Any, messages: list[Any]) -> Any:
        if schema is ClarificationAssessment:
            return ClarificationAssessment(
                is_clear=is_clear,
                reasoning="Clear role and city." if is_clear else "Generic role and broad state.",
                questions=questions or ([] if is_clear else ["Which engineering discipline?", "Which city in Texas?"]),
                detected_country_code="in" if is_clear else "us",
                default_currency="INR" if is_clear else "USD",
            )
        if schema is ClarificationResolution:
            return ClarificationResolution(
                clarified_role="Software Engineer",
                clarified_location="Austin, Texas",
                seniority="Mid-Senior",
                work_mode="hybrid",
                currency="USD",
                country_code="us",
                assumptions_made=["Interpreted broad answer into Austin, Texas metro."],
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Data Analyst", "BI Data Analyst"],
                location_query="Bangalore",
                country_code="in",
                date_range_days=30,
                target_postings=60,
                rationale="Standard title variants.",
            )
        if schema is BatchExtraction:
            text = messages[1].content
            marker = "Batch index: "
            idx_line = [ln for ln in text.splitlines() if ln.startswith(marker)][0]
            batch_idx = int(idx_line.split(marker)[1].strip())
            if batch_tracker is not None:
                batch_tracker.append(batch_idx)
            json_part = text.split("Postings (", 1)[1].split(":\n", 1)[1]
            rows = json.loads(json_part)
            postings_out = [
                PostingSkillAnalysis(
                    posting_id=r["posting_id"],
                    is_relevant=True,
                    skills=["SQL", "Python"] if i % 2 == 0 else ["SQL"],
                )
                for i, r in enumerate(rows)
            ]
            return BatchExtraction(
                batch_index=batch_idx,
                postings=postings_out,
                notable_observations=[f"Batch {batch_idx} processed {len(rows)} postings."],
            )
        if schema is MarketBriefOutput:
            return MarketBriefOutput(
                summary="Active hiring demand with strong SQL and Python requirements.",
                insights=[
                    BriefInsight(
                        dimension="demand",
                        finding="Consistent hiring across multiple employers.",
                        confidence="High",
                        supporting_postings=20,
                    ),
                    BriefInsight(
                        dimension="compensation",
                        finding="Disclosed annual pay clusters around the median.",
                        confidence="Medium",
                        supporting_postings=10,
                    ),
                    BriefInsight(
                        dimension="skills",
                        finding="SQL appears in virtually all relevant postings.",
                        confidence="High",
                        supporting_postings=20,
                    ),
                ],
                recommendations=BriefRecommendations(
                    suggested_job_title="Data Analyst",
                    salary_band=SalaryBand(
                        currency="INR",
                        low=900000,
                        high=1200000,
                        rationale="Aligned with observed middle 50%.",
                    ),
                    top_skills=["SQL", "Python", "Power BI"],
                ),
                hiring_outlook=HiringOutlook(
                    rating="Competitive",
                    reason="Steady employer demand requires clear compensation and core analytics skills.",
                ),
            )
        raise ValueError(f"Unhandled schema: {schema}")

    return invoker


def _settings(min_relevant: int = 12, batch_size: int = 50) -> Settings:
    return Settings(
        google_api_key="fake",
        gemini_model="gemini-2.5-flash",
        gemini_fallback_model="gemini-2.5-flash-lite",
        adzuna_app_id="id",
        adzuna_app_key="key",
        min_relevant_postings=min_relevant,
        batch_size=batch_size,
        max_search_retries=2,
        default_country="us",
    )


def test_clear_request_skips_interrupt_and_completes() -> None:
    @tool("search_jobs")
    def fake_search_jobs(
        query: str = "",
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> str:
        """Stub jobs search tool returning 15 postings."""
        return json.dumps({"error": None, "returned_count": 15, "results": _make_fake_postings(15)})

    deps = GraphDeps(
        settings=_settings(),
        primary_llm=FakeToolLLM(),  # type: ignore[arg-type]
        jobs_tool=fake_search_jobs,
        structured_invoker=_make_structured_invoker(is_clear=True),
    )
    graph = build_scout_graph(deps=deps)
    config = {"configurable": {"thread_id": "clear-1"}}
    result = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, config=config)

    assert "__interrupt__" not in result
    assert result["market_brief"]["metrics"]["total_relevant"] == 15
    assert result["market_brief"]["run_notes"]["questions_asked"] == []
    assert "Talent Market Brief" in result["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes_with_command() -> None:
    @tool("search_jobs")
    def fake_search_jobs(
        query: str = "",
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> str:
        """Stub jobs search tool returning 14 postings."""
        return json.dumps({"error": None, "returned_count": 14, "results": _make_fake_postings(14)})

    deps = GraphDeps(
        settings=_settings(),
        primary_llm=FakeToolLLM(),  # type: ignore[arg-type]
        jobs_tool=fake_search_jobs,
        structured_invoker=_make_structured_invoker(is_clear=False),
    )
    graph = build_scout_graph(deps=deps)
    config = {"configurable": {"thread_id": "ambiguous-1"}}

    paused = graph.invoke({"role": "Engineer", "location": "Texas"}, config=config)
    assert "__interrupt__" in paused
    interrupt_payload = paused["__interrupt__"][0].value
    assert len(interrupt_payload["questions"]) == 2

    resumed = graph.invoke(Command(resume=["Software Engineer", "Austin"]), config=config)
    assert "__interrupt__" not in resumed
    brief = resumed["market_brief"]
    assert brief["role"] == "Software Engineer"
    assert brief["location"] == "Austin, Texas"
    assert len(brief["run_notes"]["questions_asked"]) == 2
    assert brief["run_notes"]["answers_given"] == ["Software Engineer", "Austin"]


def test_broaden_retry_caps_at_two_when_postings_sparse() -> None:
    call_counter = {"count": 0}

    @tool("search_jobs")
    def sparse_search_jobs(
        query: str = "",
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> str:
        """Stub jobs search tool returning sparse postings."""
        idx = call_counter["count"]
        call_counter["count"] += 1
        rows = _make_fake_postings(2, prefix=f"sparse-{idx}")
        for r in rows:
            r["title"] = f"{r['title']} (round {idx})"
        return json.dumps({"error": None, "returned_count": 2, "results": rows})

    deps = GraphDeps(
        settings=_settings(min_relevant=12),
        primary_llm=FakeToolLLM(),  # type: ignore[arg-type]
        jobs_tool=sparse_search_jobs,
        structured_invoker=_make_structured_invoker(is_clear=True),
    )
    graph = build_scout_graph(deps=deps)
    result = graph.invoke({"role": "Niche Quantum Architect", "location": "Smalltown"}, config={"configurable": {"thread_id": "retry-1"}})

    # Initial fetch + 2 broaden retries = 3 fetch calls total
    assert call_counter["count"] == 3
    brief = result["market_brief"]
    assert brief["run_notes"]["search_retries_used"] == 2
    assert len(brief["run_notes"]["broadening_notes"]) == 2
    assert brief["metrics"]["total_relevant"] == 6


def test_send_api_fans_out_over_200_postings_into_parallel_batches() -> None:
    batch_tracker: list[int] = []

    @tool("search_jobs")
    def large_search_jobs(
        query: str = "",
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> str:
        """Stub jobs search tool returning 225 postings."""
        return json.dumps({"error": None, "returned_count": 225, "results": _make_fake_postings(225, prefix="big")})

    deps = GraphDeps(
        settings=_settings(min_relevant=12, batch_size=50),
        primary_llm=FakeToolLLM(),  # type: ignore[arg-type]
        jobs_tool=large_search_jobs,
        structured_invoker=_make_structured_invoker(is_clear=True, batch_tracker=batch_tracker),
    )
    graph = build_scout_graph(deps=deps)
    result = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, config={"configurable": {"thread_id": "big-1"}})

    assert sorted(batch_tracker) == [0, 1, 2, 3, 4]
    assert result["market_brief"]["metrics"]["total_relevant"] == 225


def test_zero_postings_edge_case_does_not_crash() -> None:
    @tool("search_jobs")
    def empty_search_jobs(
        query: str = "",
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> str:
        """Stub jobs search tool returning zero postings and a timeout error."""
        return json.dumps({"error": "Adzuna timeout", "returned_count": 0, "results": []})

    deps = GraphDeps(
        settings=_settings(min_relevant=12),
        primary_llm=FakeToolLLM(),  # type: ignore[arg-type]
        jobs_tool=empty_search_jobs,
        structured_invoker=_make_structured_invoker(is_clear=True),
    )
    graph = build_scout_graph(deps=deps)
    result = graph.invoke({"role": "Unicorn Wrangler", "location": "Nowhere"}, config={"configurable": {"thread_id": "zero-1"}})

    brief = result["market_brief"]
    assert brief["metrics"]["total_relevant"] == 0
    assert all(ins["confidence"] == "Low" for ins in brief["insights"])
    assert all(ins["supporting_postings"] == 0 for ins in brief["insights"])


def test_fetch_postings_multi_turn_pagination_and_fallback() -> None:
    pages_seen: list[int] = []

    class FailingToolLLM:
        def bind_tools(self, tools: list[Any]) -> "FailingToolLLM":
            return self

        def invoke(self, messages: list[Any]) -> AIMessage:
            raise RuntimeError("primary quota exceeded")

    class PaginatingFallbackLLM:
        def bind_tools(self, tools: list[Any]) -> "PaginatingFallbackLLM":
            return self

        def invoke(self, messages: list[Any]) -> AIMessage:
            has_tool_msg = any(isinstance(m, ToolMessage) for m in messages)
            page = 2 if has_tool_msg else 1
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"call-p{page}",
                        "name": "search_jobs",
                        "args": {
                            "query": "Data Analyst",
                            "location": "Bangalore",
                            "country": "in",
                            "max_days_old": 30,
                            "results_per_page": 50,
                            "page": page,
                        },
                    }
                ],
            )

    @tool("search_jobs")
    def paged_search_jobs(
        query: str = "",
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> str:
        """Paginated search tool returning distinct postings per page."""
        pages_seen.append(page)
        rows = _make_fake_postings(8, prefix=f"p{page}")
        for r in rows:
            r["title"] = f"{r['title']} page {page}"
        return json.dumps({"error": None, "total_available": 100, "returned_count": 8, "results": rows})

    deps = GraphDeps(
        settings=_settings(min_relevant=12),
        primary_llm=FailingToolLLM(),  # type: ignore[arg-type]
        fallback_llm=PaginatingFallbackLLM(),  # type: ignore[arg-type]
        jobs_tool=paged_search_jobs,
        structured_invoker=_make_structured_invoker(is_clear=True),
    )
    graph = build_scout_graph(deps=deps)
    result = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, config={"configurable": {"thread_id": "multi-1"}})

    assert pages_seen == [1, 2]
    assert result["market_brief"]["metrics"]["total_relevant"] == 16


def test_compensation_confidence_capped_by_salary_sample_not_total_relevant() -> None:
    @tool("search_jobs")
    def low_pay_disclosure_search(
        query: str = "",
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> str:
        """Return 25 postings where only 2 disclose salary."""
        sal_rows = _make_fake_postings(2, prefix="sal", with_salary=True)
        for idx, r in enumerate(sal_rows):
            r["title"] = f"Data Analyst Paid #{idx}"
        rows = _make_fake_postings(23, prefix="nosal", with_salary=False) + sal_rows
        return json.dumps({"error": None, "returned_count": len(rows), "results": rows})

    deps = GraphDeps(
        settings=_settings(min_relevant=12),
        primary_llm=FakeToolLLM(),  # type: ignore[arg-type]
        jobs_tool=low_pay_disclosure_search,
        structured_invoker=_make_structured_invoker(is_clear=True),
    )
    graph = build_scout_graph(deps=deps)
    result = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, config={"configurable": {"thread_id": "comp-cap-1"}})

    brief = result["market_brief"]
    assert brief["metrics"]["total_relevant"] == 25
    assert brief["metrics"]["salary_sample_count"] == 2
    comp_insights = [i for i in brief["insights"] if i["dimension"] == "compensation"]
    assert len(comp_insights) == 1
    assert comp_insights[0]["supporting_postings"] == 2
    assert comp_insights[0]["confidence"] == "Low"


def test_batch_failure_is_isolated_without_crashing_graph() -> None:
    base_invoker = _make_structured_invoker(is_clear=True)

    def flaky_batch_invoker(schema: Any, messages: list[Any]) -> Any:
        if schema is BatchExtraction and "Batch index: 1" in messages[1].content:
            raise RuntimeError("Simulated malformed LLM batch response")
        return base_invoker(schema, messages)

    @tool("search_jobs")
    def two_batch_search(
        query: str = "",
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> str:
        """Return 80 postings across 2 batches."""
        return json.dumps({"error": None, "returned_count": 80, "results": _make_fake_postings(80, prefix="iso")})

    deps = GraphDeps(
        settings=_settings(min_relevant=12, batch_size=50),
        primary_llm=FakeToolLLM(),  # type: ignore[arg-type]
        jobs_tool=two_batch_search,
        structured_invoker=flaky_batch_invoker,
    )
    graph = build_scout_graph(deps=deps)
    result = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, config={"configurable": {"thread_id": "iso-1"}})

    brief = result["market_brief"]
    assert brief["metrics"]["total_relevant"] == 80
    assert any("batch analysis worker" in c.lower() for c in brief["run_notes"]["data_caveats"])
