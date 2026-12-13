"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Typed application settings sourced from environment variables."""

    google_api_key: str
    gemini_model: str
    gemini_fallback_model: str
    adzuna_app_id: str
    adzuna_app_key: str
    min_relevant_postings: int
    batch_size: int
    max_search_retries: int
    default_country: str

    @classmethod
    def from_env(cls) -> "Settings":
        """Load settings from current process environment."""
        return cls(
            google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
            gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite").strip()
            or "gemini-2.5-flash-lite",
            adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip(),
            adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
            min_relevant_postings=max(1, int(os.getenv("MIN_RELEVANT_POSTINGS", "12"))),
            batch_size=max(10, int(os.getenv("BATCH_SIZE", "50"))),
            max_search_retries=2,
            default_country=os.getenv("DEFAULT_COUNTRY", "us").strip().lower() or "us",
        )
