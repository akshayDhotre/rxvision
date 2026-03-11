"""
RapidOCR engine — multi-orientation with early stopping and IoU deduplication.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    text: str
    confidence: float
    bbox: np.ndarray    # shape (4, 2)
    rotation: int       # degrees: 0, 90, 180, 270

    @property
    def center(self) -> Tuple[float, float]:
        return float(self.bbox[:, 0].mean()), float(self.bbox[:, 1].mean())

    @property
    def is_vertical(self) -> bool:
        return self.rotation in (90, 270)


class OCREngine:
    """Lazy-loaded RapidOCR with multi-orientation support."""

    def __init__(self) -> None:
        self._ocr = None

    def _engine(self):
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            self._ocr = RapidOCR()
        return self._ocr

    def run(
        self,
        image: np.ndarray,
        angles: List[int] = None,
        min_confidence: float = 0.5,
        early_stop_threshold: float = 0.85,
        early_stop_min_detections: int = 8,
    ) -> List[Detection]:
        """
        Run OCR across multiple orientations.
        Early-stops if the first angle already yields high-confidence results.
        Returns deduplicated detections sorted top-to-bottom, left-to-right.
        """
        if angles is None:
            angles = [0, 90]

        all_dets: List[Detection] = []

        for angle in angles:
            dets = self._run_single(image, angle, min_confidence)
            all_dets.extend(dets)
            logger.debug("OCR %d°: %d detections", angle, len(dets))

            if angle == angles[0] and dets:
                avg = sum(d.confidence for d in dets) / len(dets)
                if avg >= early_stop_threshold and len(dets) >= early_stop_min_detections:
                    logger.debug("Early stop (avg_conf=%.2f, n=%d)", avg, len(dets))
                    break

        return self._deduplicate(all_dets)

    def format_for_llm(self, detections: List[Detection]) -> str:
        """
        Produce a position-sorted, LLM-ready text block.

        Format:  [0.97] "text"
                 [0.91] [vertical] "text"
        """
        sorted_dets = sorted(detections, key=lambda d: (d.center[1], d.center[0]))
        lines = []
        for d in sorted_dets:
            tag = " [vertical]" if d.is_vertical else ""
            lines.append(f'[{d.confidence:.2f}]{tag} "{d.text}"')
        return "\n".join(lines)

    # ── Private ───────────────────────────────────────────────────────────────

    def _run_single(self, image: np.ndarray, rotation: int, min_conf: float) -> List[Detection]:
        rotated = self._rotate(image, rotation)
        result, _ = self._engine()(rotated)
        if not result:
            return []

        dets = []
        for item in result:
            if len(item) < 3:
                continue
            bbox_raw, text, conf = item[0], item[1], item[2]
            if conf < min_conf or not text.strip():
                continue
            bbox = np.array(bbox_raw, dtype=np.float32)
            if rotation != 0:
                bbox = self._unrotate_bbox(bbox, image.shape, rotation)
            dets.append(Detection(text=text.strip(), confidence=float(conf), bbox=bbox, rotation=rotation))

        return dets

    def _deduplicate(self, dets: List[Detection], iou_threshold: float = 0.5) -> List[Detection]:
        kept: List[Detection] = []
        for det in sorted(dets, key=lambda d: d.confidence, reverse=True):
            if not any(self._iou(det, k) > iou_threshold for k in kept):
                kept.append(det)
        return kept

    @staticmethod
    def _rotate(image: np.ndarray, angle: int) -> np.ndarray:
        codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        return cv2.rotate(image, codes[angle]) if angle in codes else image

    @staticmethod
    def _unrotate_bbox(bbox: np.ndarray, shape: tuple, angle: int) -> np.ndarray:
        h, w = shape[:2]
        if angle == 90:
            return np.array([[p[1], w - p[0]] for p in bbox], dtype=np.float32)
        if angle == 180:
            return np.array([[w - p[0], h - p[1]] for p in bbox], dtype=np.float32)
        if angle == 270:
            return np.array([[h - p[1], p[0]] for p in bbox], dtype=np.float32)
        return bbox

    @staticmethod
    def _iou(a: Detection, b: Detection) -> float:
        ax1, ay1 = a.bbox[:, 0].min(), a.bbox[:, 1].min()
        ax2, ay2 = a.bbox[:, 0].max(), a.bbox[:, 1].max()
        bx1, by1 = b.bbox[:, 0].min(), b.bbox[:, 1].min()
        bx2, by2 = b.bbox[:, 0].max(), b.bbox[:, 1].max()
        iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        ih = max(0.0, min(ay2, by2) - max(ay1, by1))
        inter = iw * ih
        union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
        return inter / union if union > 0 else 0.0
