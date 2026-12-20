"""Model providers behind one interface. Add a provider here; nothing else changes."""

from __future__ import annotations

from agent.config import Settings
from agent.models.base import ModelClient


def get_model(settings: Settings) -> ModelClient:
    if settings.llm_provider == "gemini":
        from agent.models.gemini import GeminiModel

        return GeminiModel(settings.gemini_api_key, settings.gemini_model)
    raise ValueError(f"unknown LLM_PROVIDER {settings.llm_provider!r} (supported: gemini)")
