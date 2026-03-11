"""Daily-rotating CSV report writer for the demo scanner."""
from __future__ import annotations

import csv
import logging
from datetime import datetime, timezone
from pathlib import Path

from rxvision.core.schemas import ExtractionResult

logger = logging.getLogger(__name__)

FIELDS = [
    "id", "timestamp", "status", "provider", "model",
    "medicine_name", "manufacturer", "batch_number",
    "mrp", "mfg_date", "expiry_date",
    "processing_time_ms", "image_path",
]


class CSVWriter:

    def __init__(self, reports_dir: str) -> None:
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def write(self, result: ExtractionResult) -> Path:
        path = self.reports_dir / f"scan_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.csv"
        is_new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if is_new:
                w.writeheader()
            d = result.data
            w.writerow({
                "id": result.id,
                "timestamp": result.timestamp,
                "status": result.status,
                "provider": result.provider,
                "model": result.model,
                "medicine_name": d.medicine_name,
                "manufacturer": d.manufacturer,
                "batch_number": d.batch_number,
                "mrp": d.mrp,
                "mfg_date": d.mfg_date,
                "expiry_date": d.expiry_date,
                "processing_time_ms": result.processing_time_ms,
                "image_path": result.image_path,
            })
        logger.debug("CSV written | %s id=%s", path.name, result.id)
        return path
