# Sample Runs

This directory holds the two sample runs required by the assessment:
1. `run_1_clear_data_analyst_bangalore/` — Clear request (`"Data Analyst, Bangalore"`) that skips the clarifying pause.
2. `run_2_ambiguous_engineer_texas/` — Ambiguous request (`"Engineer, Texas"`) that triggers the LangGraph `interrupt()` pause, logs the clarifying questions and answers, and resumes with `Command(resume=...)`.

## Generating Live Samples

Add your live `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` to `.env` (copied from `.env.example`), then run:

```bash
python scripts/generate_samples.py
```

Each subfolder will be populated with `brief.json`, `brief.md`, and `transcript.md` from live Adzuna + Gemini execution.
