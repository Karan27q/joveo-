"""Run the two canonical assessment scenarios against live APIs and save to samples/."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from talent_scout.config import Settings
from talent_scout.graph import build_scout_graph
from talent_scout.render import render_brief_json


def _save_run(
    out_dir: Path,
    *,
    title: str,
    input_payload: dict[str, Any],
    questions: list[str],
    answers: list[str],
    result: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    brief = result["market_brief"]
    markdown = result["brief_markdown"]

    (out_dir / "brief.json").write_text(render_brief_json(brief), encoding="utf-8")
    (out_dir / "brief.md").write_text(markdown, encoding="utf-8")

    transcript_lines = [
        f"# Sample Run Transcript: {title}",
        "",
        "## Input",
        f"- **Role:** {input_payload['role']}",
        f"- **Location:** {input_payload['location']}",
        "",
        "## Human-in-the-Loop Clarifications",
    ]
    if questions:
        for i, q in enumerate(questions):
            ans = answers[i] if i < len(answers) else "(none)"
            transcript_lines.append(f"- **Q{i + 1}:** {q}")
            transcript_lines.append(f"  - **A{i + 1}:** {ans}")
    else:
        transcript_lines.append("- None (request cleared intake directly without pause).")
    transcript_lines.append("")
    (out_dir / "transcript.md").write_text("\n".join(transcript_lines), encoding="utf-8")


def main() -> None:
    settings = Settings.from_env()
    if not settings.google_api_key or not settings.adzuna_app_id or not settings.adzuna_app_key:
        raise SystemExit(
            "Missing live API credentials. Set GOOGLE_API_KEY, ADZUNA_APP_ID, and ADZUNA_APP_KEY in .env first."
        )

    graph = build_scout_graph()
    samples_root = Path("samples")

    # 1. Clear request: Data Analyst, Bangalore
    clear_input = {"role": "Data Analyst", "location": "Bangalore", "raw_request": "Data Analyst, Bangalore"}
    clear_cfg = {"configurable": {"thread_id": f"sample-clear-{uuid.uuid4()}"}}
    print("Running Sample 1 (clear): Data Analyst, Bangalore...")
    clear_res = graph.invoke(clear_input, config=clear_cfg)
    _save_run(
        samples_root / "run_1_clear_data_analyst_bangalore",
        title="Data Analyst, Bangalore (Clear Request)",
        input_payload=clear_input,
        questions=[],
        answers=[],
        result=clear_res,
    )
    print("Saved samples/run_1_clear_data_analyst_bangalore/")

    # 2. Ambiguous request: Engineer, Texas
    ambig_input = {"role": "Engineer", "location": "Texas", "raw_request": "Engineer, Texas"}
    ambig_cfg = {"configurable": {"thread_id": f"sample-ambig-{uuid.uuid4()}"}}
    print("Running Sample 2 (ambiguous): Engineer, Texas...")
    paused = graph.invoke(ambig_input, config=ambig_cfg)
    interrupts = paused.get("__interrupt__") or []
    questions: list[str] = []
    answers: list[str] = []
    if interrupts:
        payload = getattr(interrupts[0], "value", interrupts[0])
        questions = payload.get("questions") or []
        print("Agent paused with clarifying questions:")
        for idx, q in enumerate(questions, start=1):
            print(f"  Q{idx}: {q}")
        canned_answers = [
            "Backend Software Engineer",
            "Austin, Texas",
            "Mid-level, USD",
        ]
        answers = canned_answers[: max(1, len(questions))]
        final_res = graph.invoke(Command(resume=answers), config=ambig_cfg)
    else:
        final_res = paused

    _save_run(
        samples_root / "run_2_ambiguous_engineer_texas",
        title="Engineer, Texas (Ambiguous Request -> HITL Pause)",
        input_payload=ambig_input,
        questions=questions,
        answers=answers,
        result=final_res,
    )
    print("Saved samples/run_2_ambiguous_engineer_texas/")


if __name__ == "__main__":
    main()
