"""Deterministic data normalization, deduplication, and metric aggregation helpers."""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

from talent_scout.schemas import (
    BatchExtraction,
    EmployerCount,
    MarketMetrics,
    NormalizedPosting,
    SkillCount,
)

COUNTRY_DEFAULT_CURRENCY: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "es": "EUR",
    "it": "EUR",
    "nz": "NZD",
    "za": "ZAR",
    "br": "BRL",
    "mx": "MXN",
    "pl": "PLN",
    "ch": "CHF",
}

# Approximate reference FX rates relative to 1 USD (used only when user requests cross-currency output)
USD_EXCHANGE_RATES: dict[str, float] = {
    "USD": 1.0,
    "INR": 85.0,
    "GBP": 0.79,
    "EUR": 0.92,
    "CAD": 1.38,
    "AUD": 1.54,
    "SGD": 1.34,
    "NZD": 1.68,
    "CHF": 0.88,
    "ZAR": 18.0,
    "BRL": 5.7,
    "MXN": 19.5,
    "PLN": 4.0,
}

SKILL_SYNONYMS: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre sql": "PostgreSQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "ms sql": "SQL Server",
    "sql server": "SQL Server",
    "tsql": "T-SQL",
    "t-sql": "T-SQL",
    "sql": "SQL",
    "py": "Python",
    "python": "Python",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "tableau": "Tableau",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "llm": "LLMs",
    "llms": "LLMs",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "pyspark": "PySpark",
    "snowflake": "Snowflake",
    "databricks": "Databricks",
    "dbt": "dbt",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "terraform": "Terraform",
    "git": "Git",
    "github": "Git",
    "r": "R",
    "r programming": "R",
    "c++": "C++",
    "c#": "C#",
    "golang": "Go",
    "go": "Go",
    "java": "Java",
    "scala": "Scala",
    "sas": "SAS",
    "looker": "Looker",
    "etl": "ETL",
    "data visualization": "Data Visualization",
    "data visualisation": "Data Visualization",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
}


def canonicalize_skill(raw_skill: str) -> str:
    """Merge common skill spelling variants into a canonical display name."""
    cleaned = re.sub(r"\s+", " ", raw_skill.strip())
    if not cleaned:
        return ""
    key = cleaned.lower()
    if key in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[key]
    return cleaned


def normalize_text(value: str) -> str:
    """Normalize text for deduplication keys."""
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def compute_days_old(created_at: str | None, now: datetime | None = None) -> int | None:
    """Compute integer days elapsed since an ISO-8601 timestamp."""
    if not created_at:
        return None
    try:
        parsed = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        ref = now or datetime.now(timezone.utc)
        return max(0, (ref - parsed).days)
    except ValueError:
        return None


def detect_salary_period(
    salary_min: float | None,
    salary_max: float | None,
    currency: str,
    text: str,
) -> str:
    """Infer whether raw salary figures are hourly, monthly, or annual."""
    values = [v for v in (salary_min, salary_max) if v is not None and v > 0]
    if not values:
        return "unknown"
    mid = sum(values) / len(values)
    lowered = text.lower()

    if any(tok in lowered for tok in ("per hour", "/hr", "/hour", "an hour", "hourly")):
        if mid < (3000 if currency == "INR" else 500):
            return "hourly"
    if any(tok in lowered for tok in ("per month", "/month", "/mo", "a month", "monthly")):
        if mid < (300000 if currency == "INR" else 30000):
            return "monthly"
    if any(tok in lowered for tok in ("per annum", "per year", "/year", "/yr", "annual", "lpa", "ctc")):
        return "annual"

    if currency == "INR":
        if mid < 2000:
            return "hourly"
        if mid < 150000:
            return "monthly"
        return "annual"

    if mid < 300:
        return "hourly"
    if mid < 15000:
        return "monthly"
    return "annual"


def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    """Convert an amount using static approximate FX rates."""
    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst:
        return amount
    if src not in USD_EXCHANGE_RATES or dst not in USD_EXCHANGE_RATES:
        return amount
    usd_amount = amount / USD_EXCHANGE_RATES[src]
    return usd_amount * USD_EXCHANGE_RATES[dst]


def normalize_annual_salary(
    salary_min: float | None,
    salary_max: float | None,
    currency_raw: str,
    target_currency: str,
    text_context: str = "",
) -> tuple[float | None, str]:
    """Normalize raw min/max pay to an annual midpoint in target_currency."""
    values = [v for v in (salary_min, salary_max) if v is not None and v > 0]
    if not values:
        return None, "unknown"

    mid = sum(values) / len(values)
    period = detect_salary_period(salary_min, salary_max, currency_raw.upper(), text_context)

    if period == "hourly":
        annual_raw = mid * 2080.0
    elif period == "monthly":
        annual_raw = mid * 12.0
    elif period == "annual":
        annual_raw = mid
    else:
        return None, "unknown"

    converted = convert_currency(annual_raw, currency_raw, target_currency)
    return round(converted, 2), period


def normalize_adzuna_posting(
    raw: dict[str, Any],
    country_code: str,
    target_currency: str,
) -> NormalizedPosting:
    """Convert one raw Adzuna JSON job object into a NormalizedPosting."""
    posting_id = str(raw.get("id") or "").strip()
    title = str(raw.get("title") or "Untitled Role").strip()
    company_obj = raw.get("company") or {}
    company = str(
        company_obj.get("display_name") if isinstance(company_obj, dict) else company_obj or "Unknown"
    ).strip() or "Unknown"

    loc_obj = raw.get("location") or {}
    if isinstance(loc_obj, dict):
        location = str(loc_obj.get("display_name") or "").strip()
    else:
        location = str(loc_obj).strip()

    created_at = raw.get("created")
    description = re.sub(r"<[^>]+>", " ", str(raw.get("description") or "")).strip()
    description = re.sub(r"\s+", " ", description)

    sal_min = _to_float(raw.get("salary_min"))
    sal_max = _to_float(raw.get("salary_max"))
    is_predicted = str(raw.get("salary_is_predicted", "0")).strip().lower() in {"1", "true", "yes"}
    currency_raw = COUNTRY_DEFAULT_CURRENCY.get(country_code.lower(), "USD")

    annual_mid, period = normalize_annual_salary(
        sal_min,
        sal_max,
        currency_raw,
        target_currency,
        text_context=f"{title} {description}",
    )

    return NormalizedPosting(
        posting_id=posting_id or f"anon-{hash((title, company, location))}",
        title=title,
        company=company,
        location=location or country_code.upper(),
        country_code=country_code.lower(),
        created_at=created_at,
        days_old=compute_days_old(created_at),
        description=description,
        salary_min_raw=sal_min,
        salary_max_raw=sal_max,
        salary_period_raw=period,  # type: ignore[arg-type]
        salary_is_predicted=is_predicted,
        currency_raw=currency_raw,
        annual_salary_mid_target=annual_mid,
        redirect_url=str(raw.get("redirect_url") or "").strip(),
        source="adzuna",
    )


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
        return num if num > 0 else None
    except (TypeError, ValueError):
        return None


def _url_dedupe_key(url: str) -> str:
    if not url:
        return ""
    parsed = urlparse(url)
    return f"{parsed.netloc.lower()}{parsed.path.rstrip('/').lower()}"


def deduplicate_postings(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate postings by ID, canonical URL, or (title, company, location)."""
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_signatures: set[tuple[str, str, str]] = set()
    deduped: list[dict[str, Any]] = []

    def richness_score(item: dict[str, Any]) -> tuple[int, int]:
        has_sal = 1 if item.get("annual_salary_mid_target") is not None else 0
        desc_len = len(str(item.get("description") or ""))
        return (has_sal, desc_len)

    # Sort richest records first so dedupe preserves the highest-signal copy
    ordered = sorted(postings, key=richness_score, reverse=True)
    for item in ordered:
        pid = str(item.get("posting_id") or "").strip()
        url_key = _url_dedupe_key(str(item.get("redirect_url") or ""))
        sig = (
            normalize_text(str(item.get("title") or "")),
            normalize_text(str(item.get("company") or "")),
            normalize_text(str(item.get("location") or "")),
        )
        if pid and pid in seen_ids:
            continue
        if url_key and url_key in seen_urls:
            continue
        if all(sig) and sig in seen_signatures:
            continue

        if pid:
            seen_ids.add(pid)
        if url_key:
            seen_urls.add(url_key)
        if all(sig):
            seen_signatures.add(sig)
        deduped.append(item)

    return deduped


def percentile(sorted_values: list[float], pct: float) -> float | None:
    """Compute linear-interpolated percentile (0..100) on a non-empty sorted list."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low_idx = int(rank)
    high_idx = min(low_idx + 1, len(sorted_values) - 1)
    frac = rank - low_idx
    val = sorted_values[low_idx] + frac * (sorted_values[high_idx] - sorted_values[low_idx])
    return round(val, 2)


def aggregate_market_metrics(
    deduped_postings: list[dict[str, Any]],
    raw_count: int,
    batch_extractions: list[BatchExtraction],
    target_currency: str,
) -> tuple[MarketMetrics, list[str]]:
    """Combine per-posting batch LLM extractions with deterministic stats from real postings."""
    caveats: list[str] = []
    relevant_ids: set[str] = set()
    judged_ids: set[str] = set()
    per_posting_skills: dict[str, set[str]] = {}
    failed_batches = 0

    for batch in batch_extractions:
        if batch.batch_error:
            failed_batches += 1
        for item in batch.postings:
            judged_ids.add(item.posting_id)
            if not item.is_relevant:
                continue
            relevant_ids.add(item.posting_id)
            skill_set = per_posting_skills.setdefault(item.posting_id, set())
            for raw_skill in item.skills:
                canon = canonicalize_skill(raw_skill)
                if canon:
                    skill_set.add(canon)

    if failed_batches > 0:
        caveats.append(
            f"{failed_batches} batch analysis worker(s) encountered LLM errors; "
            "affected postings were retained conservatively without skill tags."
        )

    # Keep postings judged relevant plus any postings from unjudged/failed batches
    if judged_ids:
        relevant = [
            p
            for p in deduped_postings
            if p.get("posting_id") in relevant_ids or p.get("posting_id") not in judged_ids
        ]
    else:
        relevant = deduped_postings

    relevant_id_set = {p.get("posting_id") for p in relevant}
    skill_counter: Counter[str] = Counter()
    for pid, skill_set in per_posting_skills.items():
        if pid in relevant_id_set:
            for skill in skill_set:
                skill_counter[skill] += 1

    total_relevant = len(relevant)
    recent_7d = sum(1 for p in relevant if p.get("days_old") is not None and p["days_old"] <= 7)
    recent_30d = sum(1 for p in relevant if p.get("days_old") is not None and p["days_old"] <= 30)

    employer_counter: Counter[str] = Counter()
    for p in relevant:
        comp = str(p.get("company") or "").strip()
        if comp and comp.lower() != "unknown":
            employer_counter[comp] += 1

    top_employers = [
        EmployerCount(employer=emp, posting_count=cnt)
        for emp, cnt in employer_counter.most_common(8)
    ]

    explicit_salaries: list[float] = []
    predicted_salaries: list[float] = []
    for p in relevant:
        sal = p.get("annual_salary_mid_target")
        if sal is None:
            continue
        if p.get("salary_is_predicted"):
            predicted_salaries.append(float(sal))
        else:
            explicit_salaries.append(float(sal))

    disclosed_count = len(explicit_salaries)
    predicted_count = len(predicted_salaries)
    disclosure_rate = round((disclosed_count / total_relevant) * 100.0, 1) if total_relevant else 0.0

    # Prefer employer-disclosed salaries; fall back to predicted only if < 3 disclosed
    if disclosed_count >= 3:
        salary_sample = sorted(explicit_salaries)
        if predicted_count > 0:
            caveats.append(
                f"Excluded {predicted_count} Adzuna-predicted salaries from compensation percentiles; "
                f"computed from {disclosed_count} employer-disclosed postings."
            )
    elif explicit_salaries or predicted_salaries:
        salary_sample = sorted(explicit_salaries + predicted_salaries)
        caveats.append(
            f"Only {disclosed_count} postings explicitly disclosed pay; combined with "
            f"{predicted_count} Adzuna-estimated salaries for directional compensation benchmarks."
        )
    else:
        salary_sample = []
        if total_relevant > 0:
            caveats.append("No salary figures (disclosed or estimated) were present in the fetched postings.")

    top_skills = [
        SkillCount(
            skill=skill,
            posting_count=min(cnt, total_relevant),
            share_pct=round((min(cnt, total_relevant) / total_relevant) * 100.0, 1)
            if total_relevant
            else 0.0,
        )
        for skill, cnt in skill_counter.most_common(12)
        if cnt > 0
    ]

    metrics = MarketMetrics(
        total_raw_fetched=raw_count,
        total_deduped=len(deduped_postings),
        total_relevant=total_relevant,
        recent_7d_count=recent_7d,
        recent_30d_count=recent_30d,
        top_employers=top_employers,
        disclosed_pay_count=disclosed_count,
        pay_disclosure_rate_pct=disclosure_rate,
        predicted_salary_count=predicted_count,
        salary_sample_count=len(salary_sample),
        salary_currency=target_currency.upper(),
        salary_period="annual",
        salary_p25=percentile(salary_sample, 25),
        salary_median=percentile(salary_sample, 50),
        salary_p75=percentile(salary_sample, 75),
        salary_min=round(min(salary_sample), 2) if salary_sample else None,
        salary_max=round(max(salary_sample), 2) if salary_sample else None,
        top_skills=top_skills,
    )
    return metrics, caveats


def classify_confidence(supporting_postings: int, is_compensation: bool = False) -> str:
    """Apply explicit, consistent confidence thresholds."""
    if is_compensation:
        if supporting_postings >= 15:
            return "High"
        if supporting_postings >= 5:
            return "Medium"
        return "Low"

    if supporting_postings >= 20:
        return "High"
    if supporting_postings >= 8:
        return "Medium"
    return "Low"
