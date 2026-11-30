"""Pictures of fraud evidence for reviewers."""

# Postpone evaluation of type hints.
from __future__ import annotations

# OpenCV: colour maps for the heatmap.
import cv2

# NumPy: array maths on the image and heatmap.
import numpy as np


def tamper_overlay(img: np.ndarray, heat: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """``img`` with the tamper heatmap ([0, 1], same size) as a colour overlay where it is warm.

    Cool (low) areas are left untouched so the document stays readable; warm areas are tinted
    yellow to red in proportion to the heat."""
    # Make sure every heat value is inside [0, 1].
    h = np.clip(heat, 0, 1)
    # Turn heat into colours: scale to 0..255 and apply the JET map (blue = low, red = high).
    colour = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)
    # Per-pixel blend weight: 0 below heat 0.2, rising linearly to alpha at heat 0.8.
    # [..., None] adds a channel axis so it multiplies all three colour channels.
    a = (alpha * np.clip((h - 0.2) / 0.6, 0, 1))[..., None]
    # Blend: keep (1 - a) of the original image and add a of the heat colour.
    out = img.astype(np.float32) * (1 - a) + colour.astype(np.float32) * a
    # Back to valid 8-bit pixel values.
    return np.clip(out, 0, 255).astype(np.uint8)
