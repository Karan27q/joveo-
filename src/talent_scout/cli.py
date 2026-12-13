"""Interactive CLI runner for the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from talent_scout.graph import build_scout_graph
from talent_scout.render import render_brief_json


def _extract_interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", first)


def run_cli(
    *,
    role: str,
    location: str,
    seniority: str | None = None,
    work_mode: str | None = None,
    currency: str | None = None,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Run the Talent Market Scout graph interactively in the terminal."""
    console = Console()
    graph = build_scout_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state: dict[str, Any] = {
        "role": role,
        "location": location,
        "seniority": seniority,
        "work_mode": work_mode,
        "currency": currency,
        "raw_request": f"{role}, {location}",
    }

    console.print(
        Panel.fit(
            f"[bold cyan]Talent Market Scout[/bold cyan]\n"
            f"Role: [bold]{role}[/bold] | Location: [bold]{location}[/bold]",
            border_style="cyan",
        )
    )

    with console.status("[bold green]Evaluating request and planning search..."):
        result = graph.invoke(initial_state, config=config)

    while True:
        payload = _extract_interrupt_payload(result)
        if payload is None:
            break

        questions: list[str] = payload.get("questions") or []
        reasoning = payload.get("reasoning") or "Additional context is needed."
        console.print(
            Panel(
                f"[yellow]{reasoning}[/yellow]",
                title="Clarification Needed (Graph Paused)",
                border_style="yellow",
            )
        )
        answers: list[str] = []
        for idx, question in enumerate(questions, start=1):
            ans = console.input(f"[bold cyan]Q{idx}:[/bold cyan] {question}\n[bold]> [/bold]").strip()
            answers.append(ans or "Not specified")

        with console.status("[bold green]Resuming graph, fetching postings, and analysing market..."):
            result = graph.invoke(Command(resume=answers), config=config)

    brief = result.get("market_brief")
    markdown = result.get("brief_markdown") or ""

    if markdown:
        console.print()
        console.print(Markdown(markdown))

    if output_dir and brief:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "brief.json").write_text(render_brief_json(brief), encoding="utf-8")
        (out_path / "brief.md").write_text(markdown, encoding="utf-8")
        console.print(f"\n[green]Saved brief.json and brief.md to {out_path.resolve()}[/green]")

    return result


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Run the Talent Market Scout Agent on a hiring request."
    )
    parser.add_argument("--role", help="Target job role (e.g. 'Data Analyst').")
    parser.add_argument("--location", help="Target location (e.g. 'Bangalore').")
    parser.add_argument("--seniority", default=None, help="Optional seniority (e.g. 'Senior').")
    parser.add_argument(
        "--work-mode",
        choices=["remote", "hybrid", "on-site", "any"],
        default=None,
        help="Optional work arrangement.",
    )
    parser.add_argument("--currency", default=None, help="Optional 3-letter currency code (e.g. USD, INR).")
    parser.add_argument("--output-dir", default=None, help="Optional directory to save brief.json and brief.md.")
    args = parser.parse_args()

    role = args.role or input("Role (e.g. Data Analyst): ").strip()
    location = args.location or input("Location (e.g. Bangalore): ").strip()
    if not role or not location:
        raise SystemExit("Both role and location are required.")

    run_cli(
        role=role,
        location=location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
