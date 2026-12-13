"""Unit tests for the Adzuna jobs API client and @tool wrapper."""

from __future__ import annotations

import httpx

from talent_scout.config import Settings
from talent_scout.tools.adzuna import fetch_adzuna_raw


def _test_settings(app_id: str = "id", app_key: str = "key") -> Settings:
    return Settings(
        google_api_key="fake",
        gemini_model="gemini-2.5-flash",
        gemini_fallback_model="gemini-2.5-flash-lite",
        adzuna_app_id=app_id,
        adzuna_app_key=app_key,
        min_relevant_postings=12,
        batch_size=50,
        max_search_retries=2,
        default_country="us",
    )


def test_missing_adzuna_credentials_returns_graceful_error() -> None:
    res = fetch_adzuna_raw(
        query="Data Analyst",
        location="Bangalore",
        country="in",
        settings=_test_settings(app_id="", app_key=""),
    )
    assert res["error"] is not None
    assert res["results"] == []


def test_adzuna_retries_on_429_then_succeeds() -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, text="rate limit")
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [{"id": "101", "title": "Data Analyst"}],
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        res = fetch_adzuna_raw(
            query="Data Analyst",
            location="London",
            country="uk",
            settings=_test_settings(),
            client=client,
        )

    assert attempts["count"] == 2
    assert res["error"] is None
    assert res["country"] == "gb"
    assert res["returned_count"] == 1


def test_adzuna_handles_timeout_gracefully() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        res = fetch_adzuna_raw(
            query="Data Analyst",
            location="Bangalore",
            country="in",
            settings=_test_settings(),
            client=client,
        )

    assert res["error"] is not None
    assert "timeout" in res["error"].lower()
    assert res["results"] == []
