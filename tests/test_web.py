"""Integration tests for the FastAPI minimal HITL web UI."""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

import talent_scout.web as web_mod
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


class _StubToolLLM:
    def bind_tools(self, tools: list[Any]) -> "_StubToolLLM":
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        if any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(content="Done.", tool_calls=[])
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call-web-1",
                    "name": "search_jobs",
                    "args": {
                        "query": "Software Engineer",
                        "location": "Austin, Texas",
                        "country": "us",
                        "max_days_old": 30,
                        "results_per_page": 50,
                        "page": 1,
                    },
                }
            ],
        )


def _stub_invoker(schema: Any, messages: list[Any]) -> Any:
    if schema is ClarificationAssessment:
        return ClarificationAssessment(
            is_clear=False,
            reasoning="Generic role and broad state.",
            questions=["Which engineering discipline?", "Which city in Texas?"],
            detected_country_code="us",
            default_currency="USD",
        )
    if schema is ClarificationResolution:
        return ClarificationResolution(
            clarified_role="Software Engineer",
            clarified_location="Austin, Texas",
            seniority="Mid-Senior",
            work_mode="hybrid",
            currency="USD",
            country_code="us",
            assumptions_made=[],
        )
    if schema is SearchPlan:
        return SearchPlan(
            title_variants=["Software Engineer", "Backend Software Engineer"],
            location_query="Austin, Texas",
            country_code="us",
            date_range_days=30,
            target_postings=50,
            rationale="Standard search plan.",
        )
    if schema is BatchExtraction:
        return BatchExtraction(
            batch_index=0,
            postings=[
                PostingSkillAnalysis(posting_id=f"web-{i}", is_relevant=True, skills=["Python"])
                for i in range(14)
            ],
            notable_observations=["Strong demand for Python and cloud skills."],
        )
    if schema is MarketBriefOutput:
        return MarketBriefOutput(
            summary="Austin software engineering market shows steady demand across tech employers.",
            insights=[
                BriefInsight(
                    dimension="demand",
                    finding="14 relevant postings found across local employers.",
                    confidence="Medium",
                    supporting_postings=14,
                ),
                BriefInsight(
                    dimension="compensation",
                    finding="Disclosed salaries cluster near USD 140,000.",
                    confidence="Medium",
                    supporting_postings=14,
                ),
                BriefInsight(
                    dimension="skills",
                    finding="Python appears in 10 of 14 postings.",
                    confidence="Medium",
                    supporting_postings=10,
                ),
            ],
            recommendations=BriefRecommendations(
                suggested_job_title="Software Engineer",
                salary_band=SalaryBand(
                    currency="USD",
                    low=130000,
                    high=155000,
                    rationale="Anchored on middle 50%.",
                ),
                top_skills=["Python", "SQL", "AWS"],
            ),
            hiring_outlook=HiringOutlook(
                rating="Competitive",
                reason="Strong competition for mid-senior engineers in Austin.",
            ),
        )
    raise ValueError(f"Unhandled schema: {schema}")


def test_web_health_and_hitl_pause_resume_flow(monkeypatch: Any) -> None:
    @tool("search_jobs")
    def fake_search_jobs(
        query: str = "",
        location: str = "",
        country: str = "us",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> str:
        """Stub jobs search tool for web integration tests."""
        rows = [
            {
                "id": f"web-{i}",
                "title": "Software Engineer",
                "company": {"display_name": f"TechCo {i % 3}"},
                "location": {"display_name": "Austin, TX"},
                "created": "2026-12-10T10:00:00Z",
                "description": "Python, AWS, SQL",
                "salary_min": 130000,
                "salary_max": 150000,
                "salary_is_predicted": "0",
                "redirect_url": f"https://example.com/web-{i}",
            }
            for i in range(14)
        ]
        return json.dumps({"error": None, "returned_count": len(rows), "results": rows})

    settings = Settings(
        google_api_key="fake",
        gemini_model="gemini-2.5-flash",
        gemini_fallback_model="gemini-2.5-flash-lite",
        adzuna_app_id="id",
        adzuna_app_key="key",
        min_relevant_postings=12,
        batch_size=50,
        max_search_retries=2,
        default_country="us",
    )
    deps = GraphDeps(
        settings=settings,
        primary_llm=_StubToolLLM(),  # type: ignore[arg-type]
        jobs_tool=fake_search_jobs,
        structured_invoker=_stub_invoker,
    )
    monkeypatch.setattr(web_mod, "_GRAPH", build_scout_graph(deps=deps))

    client = TestClient(web_mod.app)
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json() == {"status": "ok"}

    start = client.post("/api/runs", json={"role": "Engineer", "location": "Texas"})
    assert start.status_code == 200
    body = start.json()
    assert body["status"] == "interrupted"
    assert len(body["questions"]) == 2

    resumed = client.post(
        f"/api/runs/{body['thread_id']}/resume",
        json={"answers": ["Software Engineer", "Austin"]},
    )
    assert resumed.status_code == 200
    done = resumed.json()
    assert done["status"] == "completed"
    assert done["brief"]["role"] == "Software Engineer"
    assert done["brief"]["location"] == "Austin, Texas"

    # Resuming an already-completed thread must return 409 Conflict
    second = client.post(
        f"/api/runs/{body['thread_id']}/resume",
        json={"answers": ["Ignored"]},
    )
    assert second.status_code == 409
