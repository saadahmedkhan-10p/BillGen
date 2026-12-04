"""Configuration loader for Utility Bill Decoder."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


class ConfigError(RuntimeError):
    """Raised when required configuration such as API_KEY is missing."""


@dataclass(frozen=True)
class Settings:
    model_provider: str
    model_name: str
    api_key: str


def load_settings(env_path: Path | None = None, api_key_override: str | None = None) -> Settings:
    """Load settings from .env and environment variables."""
    if env_path is None:
        env_path = Path(__file__).resolve().parent.parent / ".env"

    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)

    provider = os.getenv("MODEL_PROVIDER", "google").strip() or "google"
    model_name = os.getenv("MODEL_NAME", "gemini-3.5-flash").strip() or "gemini-3.5-flash"

    api_key = (
        (api_key_override or "").strip()
        or os.getenv("API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
    )

    if not api_key or api_key == "your-api-key-here":
        raise ConfigError(
            "Missing API key. Set API_KEY in source/.env (see source/.env.example) "
            "or enter your Google Gemini API key in the app sidebar."
        )

    return Settings(
        model_provider=provider,
        model_name=model_name,
        api_key=api_key,
    )
