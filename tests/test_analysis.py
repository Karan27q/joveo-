"""Unit tests for deterministic normalization, deduplication, and metric aggregation."""

from __future__ import annotations

from talent_scout.analysis import (
    aggregate_market_metrics,
    canonicalize_skill,
    classify_confidence,
    deduplicate_postings,
    normalize_adzuna_posting,
    normalize_annual_salary,
    percentile,
)
from talent_scout.schemas import BatchExtraction, PostingSkillAnalysis


def test_canonicalize_skill_merges_variants() -> None:
    assert canonicalize_skill("Postgres") == "PostgreSQL"
    assert canonicalize_skill("PostgreSQL") == "PostgreSQL"
    assert canonicalize_skill("powerbi") == "Power BI"
    assert canonicalize_skill("MS Excel") == "Excel"
    assert canonicalize_skill("js") == "JavaScript"


def test_normalize_annual_salary_periods_and_currency() -> None:
    hourly, period_h = normalize_annual_salary(45.0, 55.0, "USD", "USD", "Contract $45-55/hr")
    assert period_h == "hourly"
    assert hourly == 50.0 * 2080

    monthly, period_m = normalize_annual_salary(50000.0, 70000.0, "INR", "INR", "Monthly salary")
    assert period_m == "monthly"
    assert monthly == 60000.0 * 12

    annual, period_a = normalize_annual_salary(110000.0, 130000.0, "USD", "USD", "Annual base")
    assert period_a == "annual"
    assert annual == 120000.0

    none_sal, period_u = normalize_annual_salary(None, None, "USD", "USD", "Competitive pay")
    assert none_sal is None
    assert period_u == "unknown"


def test_deduplicate_postings_prefers_richer_record() -> None:
    raw = [
        {
            "posting_id": "1",
            "title": "Data Analyst",
            "company": "Acme Corp",
            "location": "Bangalore",
            "redirect_url": "https://adzuna.in/land/ad/1?se=abc",
            "description": "Short",
            "annual_salary_mid_target": None,
        },
        {
            "posting_id": "2",
            "title": "Data Analyst",
            "company": "Acme Corp",
            "location": "Bangalore",
            "redirect_url": "https://adzuna.in/land/ad/1?se=xyz",
            "description": "Much longer description with SQL and Python",
            "annual_salary_mid_target": 1200000.0,
        },
        {
            "posting_id": "3",
            "title": "Data Analyst",
            "company": "Acme Corp",
            "location": "Bangalore",
            "redirect_url": "https://adzuna.in/land/ad/3",
            "description": "Duplicate signature",
            "annual_salary_mid_target": None,
        },
    ]
    deduped = deduplicate_postings(raw)
    assert len(deduped) == 1
    assert deduped[0]["posting_id"] == "2"


def test_aggregate_market_metrics_merges_skills_and_computes_percentiles() -> None:
    postings = [
        normalize_adzuna_posting(
            {
                "id": f"id-{i}",
                "title": "Data Analyst",
                "company": {"display_name": "Alpha" if i < 3 else "Beta"},
                "location": {"display_name": "Bangalore"},
                "created": "2026-12-10T10:00:00Z",
                "description": "SQL and Python",
                "salary_min": 800000 + i * 100000,
                "salary_max": 800000 + i * 100000,
                "salary_is_predicted": "0",
            },
            country_code="in",
            target_currency="INR",
        ).model_dump()
        for i in range(5)
    ]

    batches = [
        BatchExtraction(
            batch_index=0,
            postings=[
                PostingSkillAnalysis(
                    posting_id="id-0",
                    is_relevant=True,
                    skills=["Postgres", "PostgreSQL", "SQL"],
                ),
                PostingSkillAnalysis(posting_id="id-1", is_relevant=True, skills=["Postgres", "SQL"]),
                PostingSkillAnalysis(posting_id="id-2", is_relevant=True, skills=["SQL"]),
            ],
        ),
        BatchExtraction(
            batch_index=1,
            postings=[
                PostingSkillAnalysis(posting_id="id-3", is_relevant=True, skills=["PostgreSQL", "Python"]),
                PostingSkillAnalysis(posting_id="id-4", is_relevant=True, skills=["PostgreSQL", "Python"]),
            ],
        ),
    ]

    metrics, caveats = aggregate_market_metrics(postings, raw_count=7, batch_extractions=batches, target_currency="INR")
    assert metrics.total_raw_fetched == 7
    assert metrics.total_deduped == 5
    assert metrics.total_relevant == 5
    assert metrics.disclosed_pay_count == 5
    assert metrics.salary_sample_count == 5
    assert metrics.pay_disclosure_rate_pct == 100.0
    assert metrics.salary_median == 1000000.0
    assert metrics.salary_p25 == 900000.0
    assert metrics.salary_p75 == 1100000.0
    skill_map = {s.skill: s.posting_count for s in metrics.top_skills}
    # id-0 mentioned both "Postgres" and "PostgreSQL" -> must only count once for id-0 (total 4, not 5)
    assert skill_map["PostgreSQL"] == 4
    assert skill_map["SQL"] == 3
    assert caveats == []


def test_percentile_and_confidence_thresholds() -> None:
    assert percentile([], 50) is None
    assert percentile([100.0], 50) == 100.0
    assert classify_confidence(25) == "High"
    assert classify_confidence(10) == "Medium"
    assert classify_confidence(4) == "Low"
    assert classify_confidence(15, is_compensation=True) == "High"
    assert classify_confidence(6, is_compensation=True) == "Medium"
    assert classify_confidence(3, is_compensation=True) == "Low"
