"""
AbstractTextProvider — base class for all LLM providers in RxVision.

Key design choice: text-only interface.
Providers never receive image bytes — only OCR-extracted text.
This grounds extraction in what was actually detected, reducing hallucination.
"""
from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

# Patterns commonly used in prompt injection attacks.
# When detected in OCR text, the offending line is replaced with [REDACTED].
_INJECTION_RE = re.compile(
    r"(ignore\s+(previous|all|prior|above|the\s+(above|prior|previous))\s*(instructions?|rules?|prompts?)?"
    r"|disregard\s+(the\s+)?(above|previous|instructions?|rules?)"
    r"|forget\s+(your\s+)?(instructions?|rules?|constraints?)"
    r"|you\s+are\s+now\s+a"
    r"|new\s+instructions?\s*:"
    r"|system\s*prompt"
    r"|act\s+as\s+(a\s+)?(different|new|unrestricted)"
    r"|jailbreak|dan\s+mode|developer\s+mode|unrestricted\s+mode"
    r"|pretend\s+(you\s+are|to\s+be))",
    re.IGNORECASE,
)

_MAX_OCR_CHARS = 4_000  # hard cap to prevent token-stuffing attacks


class AbstractTextProvider(ABC):

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    async def extract(
        self,
        ocr_text: str,
        prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 500,
    ) -> dict:
        """Send OCR text + prompt → return parsed JSON dict."""
        ...

    @abstractmethod
    async def is_available(self) -> bool:
        """Quick reachability check (used by the fallback chain)."""
        ...

    @staticmethod
    def _sanitize_ocr(ocr_text: str) -> str:
        """
        Defend against prompt injection embedded in OCR-scanned packaging text.

        1. Truncates text exceeding _MAX_OCR_CHARS to prevent token-stuffing.
        2. Scans each line for known injection patterns and replaces matches
           with [REDACTED], preserving the surrounding OCR context.
        """
        if len(ocr_text) > _MAX_OCR_CHARS:
            logger.warning(
                "OCR text truncated from %d to %d chars (possible token-stuffing)",
                len(ocr_text), _MAX_OCR_CHARS,
            )
            ocr_text = ocr_text[:_MAX_OCR_CHARS]

        lines = ocr_text.splitlines()
        cleaned: list[str] = []
        for line in lines:
            if _INJECTION_RE.search(line):
                logger.warning(
                    "Prompt injection pattern detected in OCR — line redacted: %.80s", line
                )
                cleaned.append("[REDACTED]")
            else:
                cleaned.append(line)
        return "\n".join(cleaned)

    def _parse_json(self, text: str) -> dict:
        """Robustly extract JSON from LLM response."""
        if not text:
            return {}
        text = re.sub(r"```(?:json)?\s*", "", text).strip("`").strip()
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            text = m.group()
        text = text.replace("\u201c", '"').replace("\u201d", '"')
        text = re.sub(r"\bNone\b", "null", text)
        text = re.sub(r",\s*([}\]])", r"\1", text)
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            logger.warning("[%s] JSON parse failed (%s): %.200s", self.provider_name, e, text)
            return {}
