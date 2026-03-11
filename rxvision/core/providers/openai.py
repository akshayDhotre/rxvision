"""OpenAI GPT — text-only mode."""
from __future__ import annotations
import logging
from openai import AsyncOpenAI
from rxvision.core.providers.base import AbstractTextProvider

logger = logging.getLogger(__name__)


class OpenAIProvider(AbstractTextProvider):

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self._client = AsyncOpenAI(api_key=api_key)
        self._model_name = model

    @property
    def provider_name(self) -> str: return "openai"

    @property
    def model_name(self) -> str: return self._model_name

    async def extract(self, ocr_text: str, prompt: str, temperature: float = 0.1, max_tokens: int = 500) -> dict:
        # System message carries instructions; user message carries untrusted OCR data.
        safe_ocr = self._sanitize_ocr(ocr_text)
        response = await self._client.chat.completions.create(
            model=self._model_name,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"<ocr_data>\n{safe_ocr}\n</ocr_data>"},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = response.choices[0].message.content or ""
        logger.debug("[openai] %.200s", text)
        return self._parse_json(text)

    async def is_available(self) -> bool:
        try:
            await self._client.models.list()
            return True
        except Exception:
            return False
