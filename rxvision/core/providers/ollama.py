"""Ollama — local models, used as fallback."""
from __future__ import annotations
import logging
import httpx
from rxvision.core.providers.base import AbstractTextProvider

logger = logging.getLogger(__name__)


class OllamaProvider(AbstractTextProvider):

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "ministral-3:3b") -> None:
        self._base_url = base_url.rstrip("/")
        self._model_name = model

    @property
    def provider_name(self) -> str: return "ollama"

    @property
    def model_name(self) -> str: return self._model_name

    async def extract(self, ocr_text: str, prompt: str, temperature: float = 0.1, max_tokens: int = 500) -> dict:
        # The /api/generate endpoint supports a separate "system" field, keeping
        # instructions isolated from the untrusted OCR data in "prompt".
        safe_ocr = self._sanitize_ocr(ocr_text)
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                f"{self._base_url}/api/generate",
                json={
                    "model": self._model_name,
                    "system": prompt,
                    "prompt": f"<ocr_data>\n{safe_ocr}\n</ocr_data>",
                    "stream": False,
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                },
            )
            resp.raise_for_status()
            text = resp.json().get("response", "")
        logger.debug("[ollama] %.200s", text)
        return self._parse_json(text)

    async def is_available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                return (await client.get(f"{self._base_url}/api/tags")).status_code == 200
        except Exception:
            return False
