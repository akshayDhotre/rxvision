"""Config loader — config.yml for parameters, .env for secrets."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings


class ProviderModels(BaseModel):
    google: str = "gemini-2.0-flash"
    openai: str = "gpt-4o-mini"
    anthropic: str = "claude-haiku-4-5-20251001"
    ollama: str = "ministral-3:3b"


class ProviderConfig(BaseModel):
    primary: str = "google"
    fallback: str = "ollama"
    models: ProviderModels = ProviderModels()


class OCRConfig(BaseModel):
    angles: List[int] = [0, 90]
    min_confidence: float = 0.5
    early_stop_threshold: float = 0.85
    early_stop_min_detections: int = 8


class PreprocessingConfig(BaseModel):
    max_dimension: int = 1024
    use_clahe: bool = True
    use_denoise: bool = True
    clahe_clip_limit: float = 2.0
    denoise_strength: int = 5


class LLMConfig(BaseModel):
    temperature: float = 0.1
    max_tokens: int = 500


class StorageConfig(BaseModel):
    save_images: bool = True
    output_dir: str = "./output/captures"
    reports_dir: str = "./output/reports"


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "text"
    file: str = "./logs/rxvision.log"


class Config(BaseModel):
    provider: ProviderConfig = ProviderConfig()
    ocr: OCRConfig = OCRConfig()
    preprocessing: PreprocessingConfig = PreprocessingConfig()
    llm: LLMConfig = LLMConfig()
    storage: StorageConfig = StorageConfig()
    logging: LoggingConfig = LoggingConfig()


class Secrets(BaseSettings):
    google_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"

    model_config = {"env_file": ".env", "extra": "ignore"}


@lru_cache
def get_config() -> Config:
    path = Path("config.yml")
    if path.exists():
        with open(path) as f:
            return Config(**(yaml.safe_load(f) or {}))
    return Config()


@lru_cache
def get_secrets() -> Secrets:
    return Secrets()
