"""Data models for extraction results."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4


@dataclass
class MedicineData:
    medicine_name: Optional[str] = None
    manufacturer: Optional[str] = None
    batch_number: Optional[str] = None
    mrp: Optional[float] = None       # INR
    mfg_date: Optional[str] = None    # MM/YYYY
    expiry_date: Optional[str] = None # MM/YYYY

    def fields_found(self) -> int:
        return sum(1 for v in [
            self.medicine_name, self.manufacturer, self.batch_number,
            self.mrp, self.mfg_date, self.expiry_date,
        ] if v is not None)

    def as_dict(self) -> dict:
        return {
            "medicine_name": self.medicine_name,
            "manufacturer": self.manufacturer,
            "batch_number": self.batch_number,
            "mrp": self.mrp,
            "mfg_date": self.mfg_date,
            "expiry_date": self.expiry_date,
        }


@dataclass
class ExtractionResult:
    id: str = field(default_factory=lambda: str(uuid4())[:8])
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    data: MedicineData = field(default_factory=MedicineData)
    provider: str = ""
    model: str = ""
    ocr_text: str = ""
    processing_time_ms: float = 0.0
    image_path: Optional[str] = None

    @property
    def status(self) -> str:
        n = self.data.fields_found()
        if n >= 4:
            return "success"
        if n > 0:
            return "partial"
        return "failed"
