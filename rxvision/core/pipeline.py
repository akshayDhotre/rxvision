"""
ExtractionPipeline — the core processing flow.

Image → preprocess → RapidOCR → format text → LLM (text-only) → validate → result
"""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from rxvision.core.config import Config
from rxvision.core.ocr.engine import OCREngine
from rxvision.core.ocr.preprocessing import preprocess
from rxvision.core.prompts import EXTRACTION_PROMPT
from rxvision.core.providers.base import AbstractTextProvider
from rxvision.core.schemas import ExtractionResult, MedicineData
from rxvision.core.validator import validate

logger = logging.getLogger(__name__)


class ExtractionPipeline:

    def __init__(self, provider: AbstractTextProvider, config: Config) -> None:
        self.provider = provider
        self.config = config
        self._ocr = OCREngine()

    # ── Public ────────────────────────────────────────────────────────────────

    async def process_image(self, image: np.ndarray) -> ExtractionResult:
        """Process a numpy image array → ExtractionResult."""
        start = time.monotonic()
        cfg = self.config

        # 1. Preprocess
        pre = preprocess(
            image,
            max_dimension=cfg.preprocessing.max_dimension,
            use_clahe=cfg.preprocessing.use_clahe,
            use_denoise=cfg.preprocessing.use_denoise,
            clahe_clip_limit=cfg.preprocessing.clahe_clip_limit,
            denoise_strength=cfg.preprocessing.denoise_strength,
        )

        # 2. OCR
        detections = self._ocr.run(
            pre,
            angles=cfg.ocr.angles,
            min_confidence=cfg.ocr.min_confidence,
            early_stop_threshold=cfg.ocr.early_stop_threshold,
            early_stop_min_detections=cfg.ocr.early_stop_min_detections,
        )
        ocr_text = self._ocr.format_for_llm(detections)
        logger.debug("OCR text:\n%s", ocr_text)

        # 3. LLM extraction
        raw = await self.provider.extract(
            ocr_text=ocr_text,
            prompt=EXTRACTION_PROMPT,
            temperature=cfg.llm.temperature,
            max_tokens=cfg.llm.max_tokens,
        )

        # 4. Parse + validate
        data = validate(self._parse(raw))
        elapsed_ms = (time.monotonic() - start) * 1000

        logger.info(
            "Pipeline done | provider=%s/%s fields=%d/6 time=%.0fms",
            self.provider.provider_name, self.provider.model_name,
            data.fields_found(), elapsed_ms,
        )

        return ExtractionResult(
            data=data,
            provider=self.provider.provider_name,
            model=self.provider.model_name,
            ocr_text=ocr_text,
            processing_time_ms=round(elapsed_ms, 2),
        )

    async def process_file(self, path: str | Path) -> ExtractionResult:
        """Load an image file and process it."""
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not load image: {path}")
        result = await self.process_image(image)
        result.image_path = str(path)
        return result

    def process_file_sync(self, path: str | Path) -> ExtractionResult:
        """Synchronous wrapper for use in non-async contexts (e.g. CLI)."""
        return asyncio.run(self.process_file(path))

    # ── Private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _parse(raw: dict) -> MedicineData:
        return MedicineData(
            medicine_name=raw.get("medicine_name") or None,
            manufacturer=raw.get("manufacturer") or None,
            batch_number=raw.get("batch_number") or None,
            mrp=float(raw["mrp"]) if raw.get("mrp") is not None else None,
            mfg_date=raw.get("mfg_date") or None,
            expiry_date=raw.get("expiry_date") or None,
        )
