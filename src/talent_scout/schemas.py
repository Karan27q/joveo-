"""Pydantic schemas for requests, tool data, batch analysis, and the final market brief."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    """Structured intake payload for a hiring campaign request."""

    role: str = Field(..., min_length=1, description="Target job title or role.")
    location: str = Field(..., min_length=1, description="Target city, region, or country.")
    seniority: str | None = Field(default=None, description="Optional seniority level (e.g. Junior, Senior).")
    work_mode: Literal["remote", "hybrid", "on-site", "any"] | None = Field(
        default=None, description="Optional work arrangement."
    )
    currency: str | None = Field(default=None, description="Preferred 3-letter ISO currency code.")
    raw_request: str | None = Field(default=None, description="Original free-text request if provided.")


class ClarificationAssessment(BaseModel):
    """LLM assessment of whether the intake request is specific enough to search."""

    is_clear: bool = Field(
        ...,
        description="True only if both role specialization and geographic scope are unambiguous enough to search.",
    )
    reasoning: str = Field(..., description="Brief explanation of why the request is clear or ambiguous.")
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1-3 concise, targeted clarifying questions when is_clear is False; empty when True.",
    )
    detected_country_code: str = Field(
        default="us",
        description="Best-guess 2-letter Adzuna country code (e.g., us, in, gb, ca, au, de, fr, sg).",
    )
    default_currency: str = Field(
        default="USD",
        description="Default 3-letter currency code for the detected country (e.g., USD, INR, GBP).",
    )


class ClarificationResolution(BaseModel):
    """Normalized role/location parameters after incorporating user answers."""

    clarified_role: str = Field(..., description="Concrete searchable job role after resolving ambiguity.")
    clarified_location: str = Field(..., description="Concrete searchable city, state, or country.")
    seniority: str | None = Field(default=None, description="Resolved seniority if specified.")
    work_mode: Literal["remote", "hybrid", "on-site", "any"] | None = Field(
        default=None, description="Resolved work mode if specified."
    )
    currency: str = Field(..., description="Target 3-letter ISO currency code for compensation output.")
    country_code: str = Field(..., description="2-letter Adzuna country code.")
    assumptions_made: list[str] = Field(
        default_factory=list,
        description="Explicit assumptions made if the user's answer remained partial or vague.",
    )


class SearchPlan(BaseModel):
    """Search strategy drafted before calling the jobs API."""

    title_variants: list[str] = Field(
        ..., min_length=1, max_length=4, description="2-4 realistic job title search queries."
    )
    location_query: str = Field(..., description="Location string passed to the jobs API.")
    country_code: str = Field(..., description="2-letter Adzuna country code.")
    date_range_days: int = Field(default=30, ge=7, le=180, description="Maximum posting age in days.")
    target_postings: int = Field(default=60, ge=10, le=300, description="Target number of postings to gather.")
    rationale: str = Field(..., description="Short explanation of the search plan.")


class NormalizedPosting(BaseModel):
    """Normalized job posting record stored in graph state."""

    posting_id: str
    title: str
    company: str
    location: str
    country_code: str
    created_at: str | None = None
    days_old: int | None = None
    description: str = ""
    salary_min_raw: float | None = None
    salary_max_raw: float | None = None
    salary_period_raw: Literal["annual", "monthly", "hourly", "unknown"] = "unknown"
    salary_is_predicted: bool = False
    currency_raw: str = "USD"
    annual_salary_mid_target: float | None = None
    redirect_url: str = ""
    source: str = "adzuna"


class SkillCount(BaseModel):
    """Canonicalized skill count across unique postings."""

    skill: str = Field(..., description="Canonical skill name (spelling variants merged).")
    posting_count: int = Field(..., ge=0, description="Number of unique postings mentioning this skill.")
    share_pct: float = Field(default=0.0, ge=0.0, le=100.0, description="Percentage of relevant postings.")


class EmployerCount(BaseModel):
    """Employer hiring volume in the fetched sample."""

    employer: str
    posting_count: int = Field(..., ge=1)


class PostingSkillAnalysis(BaseModel):
    """Per-posting relevance judgment and extracted skills from a batch worker."""

    posting_id: str = Field(..., description="Exact posting_id from the input batch.")
    is_relevant: bool = Field(..., description="True if this posting genuinely matches the target role.")
    skills: list[str] = Field(
        default_factory=list,
        description="Distinct technical/domain skills requested in this single posting.",
    )


class BatchExtraction(BaseModel):
    """Structured output returned by each parallel batch-analysis worker."""

    batch_index: int = Field(..., ge=0)
    postings: list[PostingSkillAnalysis] = Field(
        default_factory=list,
        description="Relevance and per-posting skill extraction for each posting in this batch.",
    )
    notable_observations: list[str] = Field(
        default_factory=list,
        description="Up to 3 concise qualitative observations grounded in this batch's postings.",
    )
    batch_error: str | None = Field(
        default=None,
        description="Set only if batch extraction fell back after an LLM error.",
    )


class MarketMetrics(BaseModel):
    """Traceable quantitative metrics aggregated from real postings."""

    total_raw_fetched: int = 0
    total_deduped: int = 0
    total_relevant: int = 0
    recent_7d_count: int = 0
    recent_30d_count: int = 0
    top_employers: list[EmployerCount] = Field(default_factory=list)
    disclosed_pay_count: int = 0
    pay_disclosure_rate_pct: float = 0.0
    predicted_salary_count: int = 0
    salary_sample_count: int = 0
    salary_currency: str = "USD"
    salary_period: str = "annual"
    salary_p25: float | None = None
    salary_median: float | None = None
    salary_p75: float | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    top_skills: list[SkillCount] = Field(default_factory=list)


class BriefInsight(BaseModel):
    """Single evidence-backed finding in the market brief."""

    dimension: Literal["demand", "compensation", "skills", "market"]
    finding: str = Field(..., description="Specific, concrete finding backed by the observed postings.")
    confidence: Literal["High", "Medium", "Low"]
    supporting_postings: int = Field(
        ..., ge=0, description="Exact number of real postings supporting this insight."
    )


class SalaryBand(BaseModel):
    """Recommended pay band for the client's job description."""

    currency: str
    period: Literal["annual"] = "annual"
    low: float | None = Field(default=None, description="Recommended lower bound, or null if insufficient data.")
    high: float | None = Field(default=None, description="Recommended upper bound, or null if insufficient data.")
    rationale: str = Field(..., description="How this band relates to observed p25-p75 or why data is thin.")


class BriefRecommendations(BaseModel):
    """Actionable hiring recommendations for the customer success manager."""

    suggested_job_title: str
    salary_band: SalaryBand
    top_skills: list[str] = Field(
        default_factory=list, description="Ordered list of top skills to lead the job description with."
    )


class HiringOutlook(BaseModel):
    """Overall market difficulty assessment."""

    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(..., description="Single-line explanation grounded in volume, pay, and skill tightness.")


class RunNotes(BaseModel):
    """Audit trail of clarifications, sample size, retries, and assumptions."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_deduped: int = 0
    postings_analysed: int = 0
    search_retries_used: int = 0
    broadening_notes: list[str] = Field(default_factory=list)
    assumptions_made: list[str] = Field(default_factory=list)
    data_caveats: list[str] = Field(default_factory=list)


class MarketBriefOutput(BaseModel):
    """LLM-generated core brief fields validated via structured output."""

    summary: str = Field(..., description="2-3 sentences summarizing the market for this role and location.")
    insights: list[BriefInsight] = Field(
        ..., min_length=3, max_length=6, description="Evidence-backed insights across demand, pay, and skills."
    )
    recommendations: BriefRecommendations
    hiring_outlook: HiringOutlook


class MarketBrief(BaseModel):
    """Complete deliverable market brief combining narrative, audit trail, and metrics."""

    role: str
    location: str
    summary: str
    insights: list[BriefInsight]
    recommendations: BriefRecommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    metrics: MarketMetrics
