"""Render MarketBrief objects into JSON and client-ready Markdown."""

from __future__ import annotations

import json
from typing import Any

from talent_scout.schemas import MarketBrief


def _fmt_money(amount: float | None, currency: str) -> str:
    if amount is None:
        return "N/A"
    return f"{currency} {amount:,.0f}"


def render_brief_json(brief: MarketBrief | dict[str, Any]) -> str:
    """Serialize MarketBrief to pretty-printed JSON."""
    model = brief if isinstance(brief, MarketBrief) else MarketBrief.model_validate(brief)
    return json.dumps(model.model_dump(mode="json"), indent=2)


def render_brief_markdown(brief: MarketBrief | dict[str, Any]) -> str:
    """Render a clean, CSM-ready Markdown market brief."""
    b = brief if isinstance(brief, MarketBrief) else MarketBrief.model_validate(brief)
    m = b.metrics
    rn = b.run_notes
    cur = m.salary_currency

    lines: list[str] = [
        f"# Talent Market Brief: {b.role} — {b.location}",
        "",
        f"**Hiring Outlook:** `{b.hiring_outlook.rating}` — {b.hiring_outlook.reason}",
        "",
        "## Summary",
        b.summary,
        "",
        "## Market Snapshot",
        f"- **Relevant postings analysed:** {m.total_relevant} "
        f"(from {m.total_deduped} deduplicated / {m.total_raw_fetched} raw fetched)",
        f"- **Recency:** {m.recent_7d_count} posted in last 7 days · {m.recent_30d_count} posted in last 30 days",
        f"- **Pay disclosure rate:** {m.pay_disclosure_rate_pct:.1f}% "
        f"({m.disclosed_pay_count} explicit; {m.predicted_salary_count} API-estimated)",
        f"- **Annual compensation ({cur}):** "
        f"Median {_fmt_money(m.salary_median, cur)} · "
        f"Middle 50% (p25–p75) {_fmt_money(m.salary_p25, cur)} – {_fmt_money(m.salary_p75, cur)}",
    ]

    if m.top_employers:
        emp_str = ", ".join(f"{e.employer} ({e.posting_count})" for e in m.top_employers[:5])
        lines.append(f"- **Top hiring employers:** {emp_str}")

    lines.extend(["", "## Key Insights"])
    for ins in b.insights:
        lines.append(
            f"- **[{ins.confidence} confidence · {ins.supporting_postings} postings · {ins.dimension}]** "
            f"{ins.finding}"
        )

    lines.extend(["", "## Recommendations"])
    lines.append(f"- **Suggested Job Title:** {b.recommendations.suggested_job_title}")
    sb = b.recommendations.salary_band
    if sb.low is not None and sb.high is not None:
        lines.append(
            f"- **Recommended Annual Salary Band ({sb.currency}):** "
            f"{_fmt_money(sb.low, sb.currency)} – {_fmt_money(sb.high, sb.currency)} — {sb.rationale}"
        )
    else:
        lines.append(f"- **Recommended Annual Salary Band ({sb.currency}):** Insufficient data — {sb.rationale}")

    if b.recommendations.top_skills:
        lines.append(f"- **Lead JD Skills:** {', '.join(b.recommendations.top_skills)}")

    if m.top_skills:
        lines.extend(["", "## Top Requested Skills"])
        lines.append("| Skill | Postings | Share |")
        lines.append("|---|---:|---:|")
        for sk in m.top_skills[:10]:
            lines.append(f"| {sk.skill} | {sk.posting_count} | {sk.share_pct:.1f}% |")

    lines.extend(["", "## Run Notes & Audit Trail"])
    if rn.questions_asked:
        lines.append("- **Clarifying Q&A:**")
        for idx, q in enumerate(rn.questions_asked):
            ans = rn.answers_given[idx] if idx < len(rn.answers_given) else "(no answer)"
            lines.append(f"  - Q{idx + 1}: {q}")
            lines.append(f"    - A{idx + 1}: {ans}")
    else:
        lines.append("- **Clarifying Q&A:** None needed (request was unambiguous).")

    lines.append(
        f"- **Volume & Retries:** {rn.postings_fetched} raw fetched -> "
        f"{rn.postings_deduped} deduped -> {rn.postings_analysed} analysed "
        f"({rn.search_retries_used} broadening retries)"
    )

    if rn.broadening_notes:
        lines.append("- **Broadening applied:**")
        for note in rn.broadening_notes:
            lines.append(f"  - {note}")

    if rn.assumptions_made:
        lines.append("- **Assumptions made:**")
        for asm in rn.assumptions_made:
            lines.append(f"  - {asm}")

    if rn.data_caveats:
        lines.append("- **Data caveats:**")
        for cav in rn.data_caveats:
            lines.append(f"  - {cav}")

    lines.append("")
    return "\n".join(lines)
