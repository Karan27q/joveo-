"""Typed LangGraph state schemas for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def _merge_str_lists(existing: list[str], new: list[str]) -> list[str]:
    """Append new string items while preserving order."""
    return [*existing, *new]


class ScoutState(TypedDict):
    """Primary typed graph state persisted across nodes and human-in-the-loop interrupts."""

    # --- Step 1: Intake ---
    role: str
    location: str
    seniority: str | None
    work_mode: str | None
    currency: str | None
    raw_request: str | None

    # --- Step 2: Clarification (HITL) ---
    is_request_clear: bool
    clarification_reasoning: str
    clarifying_questions: list[str]
    clarifying_answers: list[str]
    clarified_role: str
    clarified_location: str
    country_code: str
    target_currency: str
    assumptions_made: Annotated[list[str], _merge_str_lists]

    # --- Step 3: Search planning & fetching ---
    search_plan: dict[str, Any] | None
    retry_count: int
    broadening_notes: Annotated[list[str], _merge_str_lists]
    postings: list[dict[str, Any]]
    raw_postings_count: int
    api_errors: Annotated[list[str], _merge_str_lists]

    # --- Step 4: Parallel batch analysis & aggregation ---
    batch_analyses: Annotated[list[dict[str, Any]], operator.add]
    market_metrics: dict[str, Any] | None
    batch_observations: list[str]
    data_caveats: Annotated[list[str], _merge_str_lists]

    # --- Step 5: Final deliverable ---
    market_brief: dict[str, Any] | None
    brief_markdown: str


class BatchState(TypedDict):
    """Payload passed to each parallel `analyse_batch` node via LangGraph Send()."""

    batch_index: int
    batch_postings: list[dict[str, Any]]
    clarified_role: str
    clarified_location: str
    seniority: str | None
