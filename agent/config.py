"""Settings read from the environment (and `.env`), in one place."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    store_url: str
    db_path: Path
    llm_provider: str
    gemini_api_key: str
    gemini_model: str
    max_agent_steps: int


def load_settings() -> Settings:
    return Settings(
        store_url=os.environ.get("STORE_URL", "http://127.0.0.1:8100").rstrip("/"),
        db_path=Path(os.environ.get("AGENT_DB_PATH", "data/runs.db")),
        llm_provider=os.environ.get("LLM_PROVIDER", "gemini"),
        gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        max_agent_steps=int(os.environ.get("AGENT_MAX_STEPS", "25")),
    )
