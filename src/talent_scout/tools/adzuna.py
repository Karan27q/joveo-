"""Adzuna Jobs API integration exposed as a LangChain @tool."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx
from langchain_core.tools import tool

from talent_scout.config import Settings

SUPPORTED_ADZUNA_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
    "in", "it", "mx", "nl", "nz", "pl", "ru", "sg", "us", "za",
}

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"


def fetch_adzuna_raw(
    *,
    query: str,
    location: str,
    country: str = "us",
    max_days_old: int = 30,
    results_per_page: int = 50,
    page: int = 1,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Query the Adzuna Jobs Search API with timeout, retry, and rate-limit handling."""
    cfg = settings or Settings.from_env()
    if not cfg.adzuna_app_id or not cfg.adzuna_app_key:
        return {
            "error": "ADZUNA_APP_ID or ADZUNA_APP_KEY is not configured in environment.",
            "total_available": 0,
            "returned_count": 0,
            "country": country,
            "query": query,
            "location": location,
            "results": [],
        }

    cc = country.strip().lower()
    if cc == "uk":
        cc = "gb"
    if cc not in SUPPORTED_ADZUNA_COUNTRIES:
        cc = cfg.default_country if cfg.default_country in SUPPORTED_ADZUNA_COUNTRIES else "us"

    per_page = max(1, min(50, int(results_per_page)))
    page_num = max(1, int(page))
    days_old = max(1, min(365, int(max_days_old)))

    url = f"{ADZUNA_BASE_URL}/{cc}/search/{page_num}"
    params: dict[str, Any] = {
        "app_id": cfg.adzuna_app_id,
        "app_key": cfg.adzuna_app_key,
        "what": query.strip(),
        "results_per_page": per_page,
        "max_days_old": days_old,
        "content-type": "application/json",
    }
    if location.strip():
        params["where"] = location.strip()

    own_client = client is None
    http = client or httpx.Client(timeout=15.0)
    last_error: str | None = None

    try:
        for attempt in range(3):
            try:
                resp = http.get(url, params=params)
                if resp.status_code == 429:
                    last_error = "Adzuna rate limit hit (HTTP 429)."
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if resp.status_code >= 500:
                    last_error = f"Adzuna server error (HTTP {resp.status_code})."
                    time.sleep(1.0 * (attempt + 1))
                    continue
                if resp.status_code >= 400:
                    snippet = resp.text[:250].replace("\n", " ")
                    return {
                        "error": f"Adzuna client error HTTP {resp.status_code}: {snippet}",
                        "total_available": 0,
                        "returned_count": 0,
                        "country": cc,
                        "query": query,
                        "location": location,
                        "results": [],
                    }

                payload = resp.json()
                results = payload.get("results") or []
                return {
                    "error": None,
                    "total_available": int(payload.get("count") or len(results)),
                    "returned_count": len(results),
                    "country": cc,
                    "query": query,
                    "location": location,
                    "page": page_num,
                    "results": results,
                }
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                last_error = f"Adzuna network/timeout error: {exc}"
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
    finally:
        if own_client:
            http.close()

    return {
        "error": last_error or "Unknown Adzuna API error.",
        "total_available": 0,
        "returned_count": 0,
        "country": cc,
        "query": query,
        "location": location,
        "results": [],
    }


@tool("search_jobs")
def search_jobs(
    query: str,
    location: str,
    country: str = "us",
    max_days_old: int = 30,
    results_per_page: int = 50,
    page: int = 1,
) -> str:
    """Search live job postings from the Adzuna Jobs API.

    Args:
        query: Job title or keyword phrase (e.g. "Data Analyst" or "Backend Software Engineer").
        location: Target city, state, or region (e.g. "Bangalore" or "Austin, Texas").
        country: 2-letter Adzuna country code ("us", "in", "gb", "ca", "au", "sg", "de", etc.).
        max_days_old: Maximum posting age in days (e.g. 30, 60, 90).
        results_per_page: Number of postings to fetch per page (1 to 50).
        page: 1-based result page number.

    Returns:
        JSON string containing API metadata, any error message, and fetched job postings.
    """
    payload = fetch_adzuna_raw(
        query=query,
        location=location,
        country=country,
        max_days_old=max_days_old,
        results_per_page=results_per_page,
        page=page,
    )
    return json.dumps(payload)
