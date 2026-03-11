"""
Live camera scanner — the demo mode entry point.

Controls:
  SPACE — capture frame and extract metadata
  R     — clear last result
  Q     — quit

Features:
  - Interactive camera selection at startup
  - Live OpenCV overlay with extraction results
  - Auto-recovery on camera disconnection
  - Saves captured images + daily rotating CSV
"""
from __future__ import annotations

import asyncio
import gc
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

import cv2
import numpy as np

from rxvision.core.config import Config
from rxvision.core.pipeline import ExtractionPipeline
from rxvision.core.providers.base import AbstractTextProvider
from rxvision.core.schemas import ExtractionResult
from rxvision.demo.camera import Camera, select_camera
from rxvision.demo.csv_writer import CSVWriter
from rxvision.demo.overlay import render

logger = logging.getLogger(__name__)

WINDOW = "RxVision — Live Scanner"


class LiveScanner:

    def __init__(
        self,
        pipeline: ExtractionPipeline,
        config: Config,
        camera_index: Optional[int] = None,
    ) -> None:
        self.pipeline = pipeline
        self.config   = config
        self._cam_idx = camera_index
        self._csv     = CSVWriter(config.storage.reports_dir)
        self._result: Optional[ExtractionResult] = None
        self._processing = False
        self._saved_count = 0
        self._last_gc = time.monotonic()

    # ── Public ────────────────────────────────────────────────────────────────

    def run(self) -> None:
        """Start the interactive live scanner."""
        idx = self._cam_idx if self._cam_idx is not None else select_camera()
        if idx is None:
            print("No camera available — exiting.")
            return

        camera = Camera(idx)
        if not camera.is_open:
            print(f"Could not open camera {idx}.")
            return

        provider_label = f"{self.pipeline.provider.provider_name}/{self.pipeline.provider.model_name}"
        print(f"\nRxVision — Camera {idx}  |  {provider_label}")
        print("SPACE=Capture   R=Reset   Q=Quit\n")

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

        try:
            self._loop(camera, provider_label)
        finally:
            camera.release()
            cv2.destroyAllWindows()
            print(f"\nSession ended. {self._saved_count} captures saved.")

    # ── Main loop ─────────────────────────────────────────────────────────────

    def _loop(self, camera: Camera, provider_label: str) -> None:
        while True:
            ok, frame = camera.read()

            if not ok or frame is None:
                if not camera.recover():
                    print("Camera lost and could not be recovered.")
                    break
                continue

            display = render(
                frame,
                provider_label=provider_label,
                result=self._result,
                saved_count=self._saved_count,
                processing=self._processing,
            )
            cv2.imshow(WINDOW, display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord(" "):
                self._capture(frame)
            elif key == ord("r"):
                self._result = None

            # Periodic GC to prevent memory growth (~every 30s)
            if time.monotonic() - self._last_gc > 30:
                gc.collect()
                self._last_gc = time.monotonic()

    # ── Capture & extract ─────────────────────────────────────────────────────

    def _capture(self, frame: np.ndarray) -> None:
        if self._processing:
            return

        self._processing = True
        request_id = str(uuid4())[:8]
        image_path = self._save_image(frame, request_id)

        try:
            result = asyncio.run(self.pipeline.process_image(frame))
            result.id = request_id
            result.image_path = image_path

            self._result = result
            self._csv.write(result)
            self._saved_count += 1

            d = result.data
            print(
                f"[{result.id}] {result.status.upper()} | "
                f"{d.medicine_name or '—'} | "
                f"Batch: {d.batch_number or '—'} | "
                f"Exp: {d.expiry_date or '—'} | "
                f"{result.processing_time_ms:.0f}ms"
            )

        except Exception as exc:
            logger.exception("Extraction error: %s", exc)
            print(f"  Error: {exc}")
        finally:
            self._processing = False

    def _save_image(self, frame: np.ndarray, request_id: str) -> Optional[str]:
        if not self.config.storage.save_images:
            return None
        try:
            date_dir = Path(self.config.storage.output_dir) / datetime.now(timezone.utc).strftime("%Y-%m-%d")
            date_dir.mkdir(parents=True, exist_ok=True)
            path = date_dir / f"{request_id}.jpg"
            cv2.imwrite(str(path), frame)
            return str(path)
        except Exception as exc:
            logger.warning("Image save failed: %s", exc)
            return None
