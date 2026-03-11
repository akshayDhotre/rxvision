"""Anthropic Claude — text-only mode."""
from __future__ import annotations
import logging
import anthropic
from rxvision.core.providers.base import AbstractTextProvider

logger = logging.getLogger(__name__)


class AnthropicProvider(AbstractTextProvider):

    def __init__(self, api_key: str, model: str = "claude-haiku-4-5-20251001") -> None:
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self._model_name = model

    @property
    def provider_name(self) -> str: return "anthropic"

    @property
    def model_name(self) -> str: return self._model_name

    async def extract(self, ocr_text: str, prompt: str, temperature: float = 0.1, max_tokens: int = 500) -> dict:
        # system= keeps instructions separate from untrusted OCR data in the user turn.
        safe_ocr = self._sanitize_ocr(ocr_text)
        response = await self._client.messages.create(
            model=self._model_name,
            max_tokens=max_tokens,
            system=prompt,
            messages=[{"role": "user", "content": f"<ocr_data>\n{safe_ocr}\n</ocr_data>"}],
        )
        text = response.content[0].text
        logger.debug("[anthropic] %.200s", text)
        return self._parse_json(text)

    async def is_available(self) -> bool:
        try:
            await self._client.messages.create(
                model=self._model_name, max_tokens=5,
                messages=[{"role": "user", "content": "ping"}],
            )
            return True
        except Exception:
            return False
