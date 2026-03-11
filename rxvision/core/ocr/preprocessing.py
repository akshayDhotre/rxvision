"""Image preprocessing: resize → CLAHE → denoise."""
from __future__ import annotations
import cv2
import numpy as np


def preprocess(
    image: np.ndarray,
    max_dimension: int = 1024,
    use_clahe: bool = True,
    use_denoise: bool = True,
    clahe_clip_limit: float = 2.0,
    denoise_strength: int = 5,
) -> np.ndarray:
    h, w = image.shape[:2]
    if max(h, w) > max_dimension:
        scale = max_dimension / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    if use_clahe:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))
        image = cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)

    if use_denoise:
        image = cv2.fastNlMeansDenoisingColored(image, None, denoise_strength, denoise_strength, 7, 21)

    return image
