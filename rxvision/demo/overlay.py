"""
OpenCV overlay renderer.

Draws a clean status bar + result panel on top of the live camera feed.

Layout:
  ┌──────────────────────────────────────────┐
  │  RxVision  │  Gemini Flash  │  [status]  │  ← header bar
  │                                          │
  │            [LIVE CAMERA FEED]            │
  │                                          │
  ├──────────────────────────────────────────┤
  │  Medicine : Nazodrop AF                  │  ← result panel
  │  Mfg      : BDR Pharma Pvt. Ltd         │    (shown after capture)
  │  Batch    : HND0173A                     │
  │  MRP      : ₹150.00                     │
  │  Mfg Date : 06/2024   Exp : 05/2026     │
  ├──────────────────────────────────────────┤
  │  [SPACE] Capture  [R] Reset  [Q] Quit   │  ← footer bar
  └──────────────────────────────────────────┘
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from rxvision.core.schemas import ExtractionResult

# Colour palette (BGR)
_BLACK  = (0,   0,   0)
_WHITE  = (255, 255, 255)
_GREEN  = (80,  200, 80)
_ORANGE = (30,  150, 255)
_RED    = (60,  60,  220)
_GRAY   = (60,  60,  60)
_DARK   = (25,  25,  25)

_FONT     = cv2.FONT_HERSHEY_SIMPLEX
_BAR_H    = 36
_PANEL_H  = 140
_FOOTER_H = 34
_PAD      = 10


def render(
    frame: np.ndarray,
    provider_label: str,
    result: Optional[ExtractionResult],
    saved_count: int,
    processing: bool = False,
) -> np.ndarray:
    """
    Return a new frame with header, result panel, and footer overlaid.
    Does not modify the input frame.
    """
    out = frame.copy()
    h, w = out.shape[:2]

    _draw_header(out, w, provider_label, saved_count)
    _draw_footer(out, h, w)

    if processing:
        _draw_processing(out, h, w)
    elif result is not None:
        _draw_result(out, h, w, result)
    else:
        _draw_idle(out, h, w)

    return out


# ── Sections ──────────────────────────────────────────────────────────────────

def _draw_header(frame, w, provider_label, saved_count):
    cv2.rectangle(frame, (0, 0), (w, _BAR_H), _DARK, -1)
    cv2.putText(frame, "RxVision", (10, 24), _FONT, 0.65, _GREEN, 2)
    mid = f"  |  {provider_label}"
    cv2.putText(frame, mid, (120, 24), _FONT, 0.52, _WHITE, 1)
    saved_txt = f"Saved: {saved_count}"
    tw, _ = cv2.getTextSize(saved_txt, _FONT, 0.5, 1)[0]
    cv2.putText(frame, saved_txt, (w - tw - _PAD, 24), _FONT, 0.5, _ORANGE, 1)


def _draw_footer(frame, h, w):
    y0 = h - _FOOTER_H
    cv2.rectangle(frame, (0, y0), (w, h), _DARK, -1)
    controls = "[SPACE] Capture    [R] Reset    [Q] Quit"
    cv2.putText(frame, controls, (_PAD, h - 10), _FONT, 0.5, _WHITE, 1)


def _draw_idle(frame, h, w):
    y0 = h - _FOOTER_H - _BAR_H
    cv2.rectangle(frame, (0, y0), (w, y0 + _BAR_H), _GRAY, -1)
    cv2.putText(frame, "Press SPACE to capture", (_PAD, y0 + 24), _FONT, 0.55, _WHITE, 1)


def _draw_processing(frame, h, w):
    y0 = h - _FOOTER_H - _BAR_H
    cv2.rectangle(frame, (0, y0), (w, y0 + _BAR_H), _DARK, -1)
    cv2.putText(frame, "Extracting...", (_PAD, y0 + 24), _FONT, 0.6, _ORANGE, 2)


def _draw_result(frame, h, w, result: ExtractionResult):
    y0 = h - _FOOTER_H - _PANEL_H
    cv2.rectangle(frame, (0, y0), (w, y0 + _PANEL_H), _DARK, -1)

    status_colour = _GREEN if result.status == "success" else _ORANGE if result.status == "partial" else _RED
    d = result.data

    lines = [
        ("Medicine ", d.medicine_name or "—"),
        ("Mfg      ", d.manufacturer  or "—"),
        ("Batch    ", d.batch_number  or "—"),
        ("MRP      ", f"\u20b9{d.mrp:.2f}" if d.mrp else "—"),
        ("Mfg Date ", f"{d.mfg_date or '—'}   Exp: {d.expiry_date or '—'}"),
    ]

    # Status dot + timing
    status_txt = f"{result.status.upper()}  {result.processing_time_ms:.0f}ms"
    cv2.putText(frame, status_txt, (w - 160, y0 + 20), _FONT, 0.48, status_colour, 1)

    for i, (label, value) in enumerate(lines):
        y = y0 + 22 + i * 24
        cv2.putText(frame, label, (_PAD, y), _FONT, 0.48, _ORANGE, 1)
        cv2.putText(frame, value, (90, y), _FONT, 0.48, _WHITE, 1)
