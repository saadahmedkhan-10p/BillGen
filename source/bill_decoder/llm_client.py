"""Gemini API client wrapper with retry and error handling."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from PIL import Image, UnidentifiedImageError

from .config import Settings


class LLMClientError(RuntimeError):
    """Raised when an image cannot be read or the LLM call fails."""


class GeminiClient:
    """Thin wrapper around the Google GenAI SDK with retries."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = genai.Client(api_key=settings.api_key)

    @staticmethod
    def load_image_part(image_source: Path | bytes) -> types.Part:
        """Load and validate an image file or bytes into a Gemini Part."""
        try:
            if isinstance(image_source, Path):
                raw = image_source.read_bytes()
            else:
                raw = image_source

            img = Image.open(io.BytesIO(raw))
            img.verify()
            fmt = (img.format or "PNG").upper()
            mime_map = {
                "PNG": "image/png",
                "JPEG": "image/jpeg",
                "JPG": "image/jpeg",
                "WEBP": "image/webp",
            }
            mime_type = mime_map.get(fmt, "image/png")
            return types.Part.from_bytes(data=raw, mime_type=mime_type)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise LLMClientError(f"Unreadable or invalid bill image: {exc}") from exc

    def generate(
        self,
        prompt: str,
        image_source: Path | bytes | None = None,
        json_mode: bool = False,
        temperature: float = 0.0,
        max_retries: int = 4,
    ) -> str:
        """Call Gemini with optional image input and exponential backoff retries."""
        contents: list[Any] = []
        if image_source is not None:
            contents.append(self.load_image_part(image_source))
        contents.append(prompt)

        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        config = types.GenerateContentConfig(**config_kwargs)

        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.settings.model_name,
                    contents=contents,
                    config=config,
                )
                text = (response.text or "").strip()
                if not text:
                    raise LLMClientError("Model returned an empty response.")
                return text
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                msg = str(exc).lower()
                is_transient = any(
                    token in msg for token in ("429", "503", "resource exhausted", "quota", "unavailable", "timeout")
                )
                if not is_transient or attempt == max_retries - 1:
                    break
                sleep_s = 2 ** (attempt + 1)
                time.sleep(sleep_s)

        raise LLMClientError(f"Model request failed: {last_err}") from last_err
