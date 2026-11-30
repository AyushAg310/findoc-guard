"""Shadow removal and illumination normalisation (FR-CAP-05).

Phone photos of paper have uneven lighting: a hand's shadow, a lamp on one side. We model
each colour channel as ``observed = reflectance x illumination`` and estimate the slowly
varying illumination (the paper's background brightness) by removing the text:

1. **Dilate** with a kernel larger than a stroke: bright paper spreads over thin dark text.
2. **Median blur** with a large kernel: smooths what is left into a background estimate.
3. **Divide** the channel by the background and rescale: shadows (low background) are lifted,
   bright areas are left alone, and the paper becomes uniformly white.

Kernel sizes scale with the image so the method works at any resolution.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# OpenCV: dilation, median blur, channel split/merge.
import cv2

# NumPy: arithmetic on pixel arrays.
import numpy as np


def _odd(n: float, minimum: int = 3) -> int:
    # Kernel sizes must be odd integers (so they have a centre pixel) and at least `minimum`.
    k = max(minimum, int(n))
    # If even, bump up by one.
    return k if k % 2 == 1 else k + 1


def estimate_background(channel: np.ndarray) -> np.ndarray:
    # Longest image side, used to scale the kernels to the resolution.
    side = max(channel.shape[:2])
    # Dilate (take the local maximum) so bright paper spreads over thin dark strokes of text.
    dil = cv2.dilate(channel, np.ones((_odd(side / 150), _odd(side / 150)), np.uint8))
    # A large median blur smooths what is left into a gently varying background estimate.
    # OpenCV's medianBlur on 8-bit images accepts kernels up to 255.
    return cv2.medianBlur(dil, min(_odd(side / 30), 255))


def normalize_illumination(img: np.ndarray) -> np.ndarray:
    """Return a copy of a BGR image with uneven lighting and shadows removed."""
    # Corrected channels are collected here.
    channels = []
    # Work on blue, green and red separately.
    for ch in cv2.split(img):
        # Estimated lighting for this channel, as floats for division.
        bg = estimate_background(ch).astype(np.float32)
        # Divide out the lighting (avoid dividing by zero) and scale so paper becomes 255.
        norm = ch.astype(np.float32) / np.maximum(bg, 1.0) * 255.0
        # Back to valid 8-bit values.
        channels.append(np.clip(norm, 0, 255).astype(np.uint8))
    # Recombine the three channels into one colour image.
    return cv2.merge(channels)


def background_unevenness(img: np.ndarray) -> float:
    """Std-dev of the estimated background brightness (lower = more even lighting)."""
    # Convert to grey if the image is in colour.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    # Spread of the background brightness: large when one side is in shadow.
    return float(np.std(estimate_background(gray)))
