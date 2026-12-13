"""Minimal FastAPI web application handling LangGraph HITL pause/resume."""

from __future__ import annotations

import uuid
from typing import Any, Literal

import anyio
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from talent_scout.graph import build_scout_graph

app = FastAPI(title="Talent Market Scout Agent", version="0.1.0")
_GRAPH = build_scout_graph()


class StartRunRequest(BaseModel):
    role: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    seniority: str | None = None
    work_mode: Literal["remote", "hybrid", "on-site", "any"] | None = None
    currency: str | None = None


class ResumeRunRequest(BaseModel):
    answers: list[str] = Field(..., min_length=1)


def _format_graph_response(thread_id: str, result: dict[str, Any]) -> dict[str, Any]:
    interrupts = result.get("__interrupt__")
    if interrupts:
        payload = getattr(interrupts[0], "value", interrupts[0])
        return {
            "status": "interrupted",
            "thread_id": thread_id,
            "reasoning": payload.get("reasoning", ""),
            "questions": payload.get("questions", []),
        }
    return {
        "status": "completed",
        "thread_id": thread_id,
        "brief": result.get("market_brief"),
        "markdown": result.get("brief_markdown", ""),
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    """Simple liveness endpoint."""
    return {"status": "ok"}


@app.post("/api/runs")
async def start_run(req: StartRunRequest) -> dict[str, Any]:
    """Start a new Talent Market Scout graph run."""
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "role": req.role.strip(),
        "location": req.location.strip(),
        "seniority": req.seniority.strip() if req.seniority else None,
        "work_mode": req.work_mode,
        "currency": req.currency.strip().upper() if req.currency else None,
        "raw_request": f"{req.role.strip()}, {req.location.strip()}",
    }
    try:
        result = await anyio.to_thread.run_sync(lambda: _GRAPH.invoke(initial_state, config=config))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return _format_graph_response(thread_id, result)


@app.post("/api/runs/{thread_id}/resume")
async def resume_run(thread_id: str, req: ResumeRunRequest) -> dict[str, Any]:
    """Resume a paused run on the same MemorySaver thread using Command(resume=...)."""
    config = {"configurable": {"thread_id": thread_id}}
    try:
        state_snap = _GRAPH.get_state(config)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=404, detail=f"Thread not found: {exc}") from exc

    if not state_snap or not state_snap.values:
        raise HTTPException(status_code=404, detail="Unknown thread_id.")
    if not getattr(state_snap, "interrupts", None) and not getattr(state_snap, "next", None):
        raise HTTPException(status_code=409, detail="Run is already completed and not awaiting clarification.")

    try:
        result = await anyio.to_thread.run_sync(
            lambda: _GRAPH.invoke(Command(resume=req.answers), config=config)
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return _format_graph_response(thread_id, result)


_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Talent Market Scout</title>
  <style>
    :root {
      --bg: #0b1020;
      --card: #141b2d;
      --border: #24304d;
      --text: #e6ebf5;
      --muted: #93a1be;
      --accent: #6366f1;
      --accent-hover: #4f46e5;
      --green: #10b981;
      --amber: #f59e0b;
      --red: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 2rem 1rem;
    }
    .container { max-width: 900px; margin: 0 auto; }
    h1 { margin: 0 0 0.25rem; font-size: 1.8rem; }
    .subtitle { color: var(--muted); margin: 0 0 1.5rem; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem 1.5rem;
      margin-bottom: 1.25rem;
    }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.9rem; }
    label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 0.3rem; }
    input, select {
      width: 100%; padding: 0.6rem 0.75rem; border-radius: 8px;
      border: 1px solid var(--border); background: #0f1526; color: var(--text);
      font-size: 0.95rem;
    }
    button {
      background: var(--accent); color: white; border: none; border-radius: 8px;
      padding: 0.65rem 1.2rem; font-size: 0.95rem; font-weight: 600; cursor: pointer;
    }
    button:hover { background: var(--accent-hover); }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .btn-secondary { background: #24304d; }
    .btn-secondary:hover { background: #314166; }
    .hidden { display: none; }
    .badge {
      display: inline-block; padding: 0.15rem 0.55rem; border-radius: 999px;
      font-size: 0.78rem; font-weight: 600; margin-right: 0.4rem;
    }
    .badge-high, .badge-favourable { background: rgba(16,185,129,0.18); color: #34d399; }
    .badge-medium, .badge-competitive { background: rgba(245,158,11,0.18); color: #fbbf24; }
    .badge-low, .badge-hard { background: rgba(239,68,68,0.18); color: #f87171; }
    .question-box { margin-bottom: 0.9rem; }
    .status-line { color: var(--muted); font-size: 0.9rem; margin-top: 0.75rem; }
    .metrics-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 0.75rem; margin: 1rem 0;
    }
    .metric {
      background: #0f1526; border: 1px solid var(--border); border-radius: 8px; padding: 0.75rem;
    }
    .metric-label { font-size: 0.78rem; color: var(--muted); }
    .metric-val { font-size: 1.1rem; font-weight: 700; margin-top: 0.2rem; }
    pre {
      background: #090d19; border: 1px solid var(--border); border-radius: 8px;
      padding: 1rem; overflow-x: auto; font-size: 0.82rem;
    }
    ul { padding-left: 1.25rem; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Talent Market Scout</h1>
    <p class="subtitle">LangGraph human-in-the-loop agent turning a hiring request into an evidence-backed market brief.</p>

    <div class="card">
      <form id="intake-form">
        <div class="grid">
          <div>
            <label for="role">Role *</label>
            <input id="role" required placeholder="e.g. Data Analyst or Engineer" />
          </div>
          <div>
            <label for="location">Location *</label>
            <input id="location" required placeholder="e.g. Bangalore or Texas" />
          </div>
          <div>
            <label for="seniority">Seniority (optional)</label>
            <input id="seniority" placeholder="e.g. Senior" />
          </div>
          <div>
            <label for="work_mode">Work Mode (optional)</label>
            <select id="work_mode">
              <option value="">Any / Unspecified</option>
              <option value="on-site">On-site</option>
              <option value="hybrid">Hybrid</option>
              <option value="remote">Remote</option>
            </select>
          </div>
          <div>
            <label for="currency">Currency (optional)</label>
            <input id="currency" placeholder="e.g. INR, USD, GBP" maxlength="3" />
          </div>
        </div>
        <div style="margin-top: 1rem; display: flex; gap: 0.75rem; align-items: center;">
          <button id="submit-btn" type="submit">Scout Market</button>
          <span id="status-line" class="status-line"></span>
        </div>
      </form>
    </div>

    <div id="clarify-card" class="card hidden">
      <h2 style="margin-top:0;">Clarification Needed</h2>
      <p id="clarify-reasoning" class="subtitle"></p>
      <form id="clarify-form">
        <div id="questions-container"></div>
        <button id="resume-btn" type="submit">Resume Analysis</button>
      </form>
    </div>

    <div id="brief-card" class="card hidden">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
        <h2 id="brief-title" style="margin:0;"></h2>
        <span id="outlook-badge" class="badge"></span>
      </div>
      <p id="outlook-reason" class="subtitle" style="margin-top:0.35rem;"></p>
      <p id="brief-summary"></p>

      <div id="metrics-grid" class="metrics-grid"></div>

      <h3>Key Insights</h3>
      <ul id="insights-list"></ul>

      <h3>Recommendations</h3>
      <div id="recommendations-box"></div>

      <h3>Run Notes</h3>
      <div id="run-notes-box"></div>

      <div style="margin-top: 1rem; display:flex; gap:0.75rem;">
        <button id="toggle-json-btn" type="button" class="btn-secondary">Toggle Raw JSON</button>
        <button id="download-md-btn" type="button" class="btn-secondary">Download Markdown</button>
      </div>
      <pre id="raw-json" class="hidden"></pre>
    </div>
  </div>

  <script>
    let currentThreadId = null;
    let latestPayload = null;

    const intakeForm = document.getElementById("intake-form");
    const clarifyCard = document.getElementById("clarify-card");
    const clarifyForm = document.getElementById("clarify-form");
    const briefCard = document.getElementById("brief-card");
    const statusLine = document.getElementById("status-line");
    const submitBtn = document.getElementById("submit-btn");
    const resumeBtn = document.getElementById("resume-btn");

    function setBusy(busy, message) {
      submitBtn.disabled = busy;
      resumeBtn.disabled = busy;
      statusLine.textContent = message || "";
    }

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
    }

    function handleResponse(data) {
      if (data.status === "interrupted") {
        currentThreadId = data.thread_id;
        document.getElementById("clarify-reasoning").textContent = data.reasoning || "";
        const container = document.getElementById("questions-container");
        container.innerHTML = "";
        (data.questions || []).forEach((q, idx) => {
          const div = document.createElement("div");
          div.className = "question-box";
          div.innerHTML = `<label>Q${idx + 1}: ${escapeHtml(q)}</label><input class="clarify-answer" required />`;
          container.appendChild(div);
        });
        clarifyCard.classList.remove("hidden");
        briefCard.classList.add("hidden");
        setBusy(false, "Paused for user clarification.");
        return;
      }

      clarifyCard.classList.add("hidden");
      renderBrief(data);
      setBusy(false, "Completed.");
    }

    function fmtMoney(val, cur) {
      if (val === null || val === undefined) return "N/A";
      return `${cur} ${Math.round(val).toLocaleString()}`;
    }

    function renderBrief(data) {
      latestPayload = data;
      const b = data.brief;
      const m = b.metrics;
      const cur = m.salary_currency;

      document.getElementById("brief-title").textContent = `${b.role} — ${b.location}`;
      const outlookEl = document.getElementById("outlook-badge");
      const rating = b.hiring_outlook.rating;
      outlookEl.textContent = rating;
      outlookEl.className = "badge " + (
        rating === "Favourable" ? "badge-favourable" :
        rating === "Competitive" ? "badge-competitive" : "badge-hard"
      );
      document.getElementById("outlook-reason").textContent = b.hiring_outlook.reason;
      document.getElementById("brief-summary").textContent = b.summary;

      document.getElementById("metrics-grid").innerHTML = `
        <div class="metric"><div class="metric-label">Relevant Postings</div><div class="metric-val">${m.total_relevant} (${m.total_deduped} deduped)</div></div>
        <div class="metric"><div class="metric-label">Median Annual Pay</div><div class="metric-val">${fmtMoney(m.salary_median, cur)}</div></div>
        <div class="metric"><div class="metric-label">Middle 50% (p25–p75)</div><div class="metric-val">${fmtMoney(m.salary_p25, cur)} – ${fmtMoney(m.salary_p75, cur)}</div></div>
        <div class="metric"><div class="metric-label">Pay Disclosure Rate</div><div class="metric-val">${m.pay_disclosure_rate_pct}%</div></div>
      `;

      const insList = document.getElementById("insights-list");
      insList.innerHTML = "";
      b.insights.forEach(ins => {
        const cls = ins.confidence === "High" ? "badge-high" : ins.confidence === "Medium" ? "badge-medium" : "badge-low";
        const li = document.createElement("li");
        li.innerHTML = `<span class="badge ${cls}">${ins.confidence} · ${ins.supporting_postings} postings</span> ${escapeHtml(ins.finding)}`;
        insList.appendChild(li);
      });

      const rec = b.recommendations;
      const sb = rec.salary_band;
      const bandText = (sb.low !== null && sb.high !== null)
        ? `${fmtMoney(sb.low, sb.currency)} – ${fmtMoney(sb.high, sb.currency)} (${escapeHtml(sb.rationale)})`
        : `Insufficient data (${escapeHtml(sb.rationale)})`;
      document.getElementById("recommendations-box").innerHTML = `
        <p><strong>Suggested Title:</strong> ${escapeHtml(rec.suggested_job_title)}</p>
        <p><strong>Salary Band:</strong> ${bandText}</p>
        <p><strong>Lead Skills:</strong> ${escapeHtml((rec.top_skills || []).join(", ") || "N/A")}</p>
      `;

      const rn = b.run_notes;
      document.getElementById("run-notes-box").innerHTML = `
        <p><strong>Sample Pipeline:</strong> ${rn.postings_fetched} raw fetched → ${rn.postings_deduped} deduped → ${rn.postings_analysed} analysed (${rn.search_retries_used} broadening retries)</p>
        ${rn.assumptions_made.length ? `<p><strong>Assumptions:</strong> ${escapeHtml(rn.assumptions_made.join("; "))}</p>` : ""}
        ${rn.data_caveats.length ? `<p><strong>Caveats:</strong> ${escapeHtml(rn.data_caveats.join("; "))}</p>` : ""}
      `;

      document.getElementById("raw-json").textContent = JSON.stringify(b, null, 2);
      briefCard.classList.remove("hidden");
    }

    intakeForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      setBusy(true, "Running LangGraph agent...");
      const payload = {
        role: document.getElementById("role").value.trim(),
        location: document.getElementById("location").value.trim(),
        seniority: document.getElementById("seniority").value.trim() || null,
        work_mode: document.getElementById("work_mode").value || null,
        currency: document.getElementById("currency").value.trim() || null,
      };
      try {
        const resp = await fetch("/api/runs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "Request failed");
        handleResponse(data);
      } catch (err) {
        setBusy(false, "Error: " + err.message);
      }
    });

    clarifyForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const answers = Array.from(document.querySelectorAll(".clarify-answer")).map(el => el.value.trim());
      setBusy(true, "Resuming paused graph and gathering postings...");
      try {
        const resp = await fetch(`/api/runs/${currentThreadId}/resume`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ answers }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "Resume failed");
        handleResponse(data);
      } catch (err) {
        setBusy(false, "Error: " + err.message);
      }
    });

    document.getElementById("toggle-json-btn").addEventListener("click", () => {
      document.getElementById("raw-json").classList.toggle("hidden");
    });

    document.getElementById("download-md-btn").addEventListener("click", () => {
      if (!latestPayload || !latestPayload.markdown) return;
      const blob = new Blob([latestPayload.markdown], { type: "text/markdown" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "market_brief.md";
      a.click();
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Serve the minimal single-page HITL web UI."""
    return _INDEX_HTML


def main() -> None:
    """Start the Uvicorn web server."""
    uvicorn.run("talent_scout.web:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
