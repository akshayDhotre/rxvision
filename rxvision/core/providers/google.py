"""Google Gemini — text-only mode using the google-genai SDK."""
from __future__ import annotations
import logging
from google import genai
from google.genai import types
from rxvision.core.providers.base import AbstractTextProvider

logger = logging.getLogger(__name__)


class GoogleProvider(AbstractTextProvider):

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self._client = genai.Client(api_key=api_key)
        self._model_name = model

    @property
    def provider_name(self) -> str: return "google"

    @property
    def model_name(self) -> str: return self._model_name

    async def extract(self, ocr_text: str, prompt: str, temperature: float = 0.1, max_tokens: int = 500) -> dict:
        safe_ocr = self._sanitize_ocr(ocr_text)
        response = await self._client.aio.models.generate_content(
            model=self._model_name,
            contents=f"<ocr_data>\n{safe_ocr}\n</ocr_data>",
            config=types.GenerateContentConfig(
                system_instruction=prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        text = response.text or ""
        logger.debug("[google] %.200s", text)
        return self._parse_json(text)

    async def is_available(self) -> bool:
        try:
            await self._client.aio.models.generate_content(
                model=self._model_name,
                contents="ping",
                config=types.GenerateContentConfig(max_output_tokens=5),
            )
            return True
        except Exception:
            return False
