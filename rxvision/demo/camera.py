"""
Camera manager: detection, interactive selection, capture, and auto-recovery.
"""
from __future__ import annotations

import logging
import os
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# macOS: suppress noisy AVFoundation logs
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")


def list_cameras(max_check: int = 6) -> List[Tuple[int, str]]:
    """
    Return (index, label) for every available camera.
    Tries indices 0..max_check-1, returns those that open successfully.
    """
    found = []
    for idx in range(max_check):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            label = f"Camera {idx}"
            found.append((idx, label))
            cap.release()
    return found


def select_camera() -> Optional[int]:
    """
    Interactively prompt the user to pick a camera.
    Returns the chosen index, or None if no cameras found.
    """
    cameras = list_cameras()
    if not cameras:
        print("No cameras detected.")
        return None

    if len(cameras) == 1:
        idx, label = cameras[0]
        print(f"Using {label}")
        return idx

    print("\nAvailable cameras:")
    for idx, label in cameras:
        print(f"  [{idx}] {label}")

    while True:
        raw = input(f"Select camera [0-{cameras[-1][0]}]: ").strip()
        if raw.isdigit() and int(raw) in [c[0] for c in cameras]:
            return int(raw)
        print("  Invalid selection — try again.")


class Camera:
    """
    Wraps a cv2.VideoCapture with resolution config and auto-recovery.
    """

    def __init__(self, index: int, width: int = 1280, height: int = 720) -> None:
        self.index = index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None
        self._open()

    # ── Public ────────────────────────────────────────────────────────────────

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.is_open:
            return False, None
        ok, frame = self._cap.read()
        return ok, frame

    def recover(self, retries: int = 5, delay: float = 1.0) -> bool:
        """Try to reconnect after a disconnection."""
        logger.warning("Camera %d lost — attempting recovery", self.index)
        self.release()
        for attempt in range(1, retries + 1):
            time.sleep(delay)
            logger.info("Recovery attempt %d/%d", attempt, retries)
            self._open()
            if self.is_open:
                logger.info("Camera %d recovered on attempt %d", self.index, attempt)
                return True
        logger.error("Camera %d could not be recovered after %d attempts", self.index, retries)
        return False

    def release(self) -> None:
        if self._cap:
            self._cap.release()
            self._cap = None

    # ── Private ───────────────────────────────────────────────────────────────

    def _open(self) -> None:
        cap = cv2.VideoCapture(self.index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap = cap
        else:
            cap.release()
            self._cap = None
