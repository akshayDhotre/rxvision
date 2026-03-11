"""
Post-extraction field validator.

Nulls out any field that doesn't match its expected pattern,
acting as a final defence against LLM hallucination on batch codes and dates.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Optional

from rxvision.core.schemas import MedicineData

logger = logging.getLogger(__name__)

_DATE_RE  = re.compile(r"^(0[1-9]|1[0-2])/20\d{2}$")
_BATCH_RE = re.compile(r"^[A-Z0-9][A-Z0-9\-\/]{3,19}$")
_MRP_MIN, _MRP_MAX = 1.0, 99_999.0

_GENERIC_NAMES = {
    "paracetamol", "ibuprofen", "amoxicillin", "metformin", "atorvastatin",
    "amlodipine", "cetirizine", "omeprazole", "aspirin", "pantoprazole",
    "azithromycin", "doxycycline", "ciprofloxacin", "metronidazole",
    "ranitidine", "clopidogrel", "losartan", "ramipril", "hydroxychloroquine",
    "montelukast", "levocetirizine", "prednisolone", "albendazole", "ivermectin",
}

_MONTH_MAP = {
    "JAN": "01", "FEB": "02", "MAR": "03", "APR": "04",
    "MAY": "05", "JUN": "06", "JUL": "07", "AUG": "08",
    "SEP": "09", "OCT": "10", "NOV": "11", "DEC": "12",
}


def validate(data: MedicineData) -> MedicineData:
    """Validate all fields; return new MedicineData with invalid fields set to None."""
    result = MedicineData(
        medicine_name=_name(data.medicine_name),
        manufacturer=_manufacturer(data.manufacturer),
        batch_number=_batch(data.batch_number),
        mrp=_mrp(data.mrp),
        mfg_date=_date(data.mfg_date, "mfg_date"),
        expiry_date=_date(data.expiry_date, "expiry_date"),
    )

    # Cross-check: expiry must be strictly after mfg
    if result.mfg_date and result.expiry_date:
        mfg = _parse_ym(result.mfg_date)
        exp = _parse_ym(result.expiry_date)
        if mfg and exp and exp <= mfg:
            logger.warning("expiry_date <= mfg_date — nulling both (%s, %s)", result.mfg_date, result.expiry_date)
            result.mfg_date = None
            result.expiry_date = None

    for f in ("medicine_name", "manufacturer", "batch_number", "mrp", "mfg_date", "expiry_date"):
        orig, new = getattr(data, f), getattr(result, f)
        if orig is not None and new is None:
            logger.info("Validator nulled %s (was %r)", f, orig)

    return result


# ── Field validators ──────────────────────────────────────────────────────────

def _name(v: Optional[str]) -> Optional[str]:
    if not v or len(v.strip()) < 3:
        return None
    if v.strip().lower().split()[0] in _GENERIC_NAMES:
        return None
    return v.strip()


def _manufacturer(v: Optional[str]) -> Optional[str]:
    return v.strip() if v and len(v.strip()) >= 3 else None


def _batch(v: Optional[str]) -> Optional[str]:
    if not v:
        return None
    c = v.strip().upper().replace(" ", "")
    return c if _BATCH_RE.match(c) else None


def _mrp(v: Optional[float]) -> Optional[float]:
    if v is None:
        return None
    return round(v, 2) if _MRP_MIN <= v <= _MRP_MAX else None


def _date(v: Optional[str], field: str) -> Optional[str]:
    if not v:
        return None
    norm = _normalise(v.strip())
    if not norm or not _DATE_RE.match(norm):
        return None
    dt = _parse_ym(norm)
    if dt:
        now = datetime.now(timezone.utc)
        if (dt.year - now.year) * 12 + (dt.month - now.month) > 120:   # > 10 years future
            logger.warning("%s '%s' is > 10 years in future — nulled", field, norm)
            return None
    return norm


def _normalise(v: str) -> Optional[str]:
    """Convert various date formats → MM/YYYY."""
    v = v.upper().strip()
    if re.match(r"^\d{2}/\d{4}$", v):
        return v
    m = re.match(r"^(\d{2})-(\d{4})$", v)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    m = re.match(r"^(\d{2})/(\d{2})$", v)
    if m:
        return f"{m.group(1)}/20{m.group(2)}"
    m = re.match(r"^([A-Z]{3})[\s/\-](\d{4})$", v)
    if m and m.group(1) in _MONTH_MAP:
        return f"{_MONTH_MAP[m.group(1)]}/{m.group(2)}"
    return None


def _parse_ym(v: str) -> Optional[datetime]:
    try:
        mm, yyyy = v.split("/")
        return datetime(int(yyyy), int(mm), 1, tzinfo=timezone.utc)
    except Exception:
        return None
