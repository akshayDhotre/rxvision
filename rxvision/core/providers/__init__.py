"""
Provider factory with automatic fallback chain.

Chain logic:
  1. Try to build the primary provider (needs API key).
  2. If primary has no key → use fallback directly.
  3. At runtime, if the primary call fails → FallbackChain tries the next provider.
"""
from __future__ import annotations

import logging
from typing import List

from rxvision.core.config import Config, Secrets
from rxvision.core.providers.base import AbstractTextProvider

logger = logging.getLogger(__name__)


class FallbackChain(AbstractTextProvider):
    """
    Transparent provider that tries a list of providers in order.
    On any exception from the primary, it silently falls back to the next.
    """

    def __init__(self, providers: List[AbstractTextProvider]) -> None:
        assert providers, "FallbackChain requires at least one provider"
        self._providers = providers

    @property
    def provider_name(self) -> str:
        return self._providers[0].provider_name

    @property
    def model_name(self) -> str:
        return self._providers[0].model_name

    async def extract(self, ocr_text: str, prompt: str, temperature: float = 0.1, max_tokens: int = 500) -> dict:
        for provider in self._providers:
            try:
                result = await provider.extract(ocr_text, prompt, temperature, max_tokens)
                if result:
                    if provider is not self._providers[0]:
                        logger.info("Fell back to %s/%s", provider.provider_name, provider.model_name)
                    return result
            except Exception as exc:
                logger.warning(
                    "Provider %s/%s failed (%s) — trying next",
                    provider.provider_name, provider.model_name, exc,
                )
        return {}

    async def is_available(self) -> bool:
        return any([await p.is_available() for p in self._providers])


def build_provider(config: Config, secrets: Secrets) -> AbstractTextProvider:
    """Build the provider chain from config."""
    chain: List[AbstractTextProvider] = []

    for name in dict.fromkeys([config.provider.primary, config.provider.fallback]):
        p = _build_single(name, config, secrets)
        if p:
            chain.append(p)

    if not chain:
        raise RuntimeError(
            "No providers could be configured. "
            "Set at least one API key in .env or start Ollama locally."
        )

    return FallbackChain(chain) if len(chain) > 1 else chain[0]


def _build_single(name: str, config: Config, secrets: Secrets) -> AbstractTextProvider | None:
    models = config.provider.models
    try:
        if name == "google":
            if not secrets.google_api_key:
                logger.warning("google: GOOGLE_API_KEY not set — skipping")
                return None
            from rxvision.core.providers.google import GoogleProvider
            return GoogleProvider(secrets.google_api_key, models.google)

        if name == "openai":
            if not secrets.openai_api_key:
                logger.warning("openai: OPENAI_API_KEY not set — skipping")
                return None
            from rxvision.core.providers.openai import OpenAIProvider
            return OpenAIProvider(secrets.openai_api_key, models.openai)

        if name == "anthropic":
            if not secrets.anthropic_api_key:
                logger.warning("anthropic: ANTHROPIC_API_KEY not set — skipping")
                return None
            from rxvision.core.providers.anthropic import AnthropicProvider
            return AnthropicProvider(secrets.anthropic_api_key, models.anthropic)

        if name == "ollama":
            from rxvision.core.providers.ollama import OllamaProvider
            return OllamaProvider(secrets.ollama_base_url, models.ollama)

    except Exception as exc:
        logger.error("Failed to build provider '%s': %s", name, exc)

    return None
