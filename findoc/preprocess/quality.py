"""Capture quality assessment (FR-CAP-03).

Decides whether a photo is good enough to process, and if not, tells the user why.

Metrics (all computed on a copy resized so its longest side is ``ANALYSIS_SIDE`` pixels,
so thresholds don't depend on the camera's resolution):

* **sharpness**: variance of the Laplacian. The Laplacian is a second-derivative filter that
  responds to edges; a sharp image has strong edges, so its response varies a lot. Blur
  smooths edges away and the variance drops.
* **dark_fraction / bright_fraction**: share of pixels that are nearly black (< 20) or fully
  saturated (> 250) in grayscale. Large values mean under- or over-exposure.
* **glare_fraction**: share of pixels saturated in *all three* colour channels and low in
  colour saturation, i.e. specular highlights from a lamp or flash.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# dataclass for the report; field for list defaults.
from dataclasses import dataclass, field

# OpenCV: resizing, colour conversion, Laplacian.
import cv2

# NumPy: pixel statistics.
import numpy as np

# Measure on a 1000-pixel version so thresholds do not depend on photo size.
ANALYSIS_SIDE = 1000


# Everything the quality check measured and decided.
@dataclass
class QualityReport:
    # Variance of the Laplacian (higher = sharper).
    sharpness: float
    # Share of nearly black pixels.
    dark_fraction: float
    # Share of blown-out white pixels.
    bright_fraction: float
    # Share of white, colourless pixels (reflections).
    glare_fraction: float
    # 0..1 summary.
    score: float
    # Blocking problems (the photo is rejected).
    issues: list[str] = field(default_factory=list)
    # Non-blocking hints.
    warnings: list[str] = field(default_factory=list)

    # Acceptable when there are no blocking issues.
    @property
    def acceptable(self) -> bool:
        return not self.issues

    # Rounded numbers for the JSON report.
    def as_dict(self) -> dict[str, float]:
        return {
            "sharpness": round(self.sharpness, 2),
            "dark_fraction": round(self.dark_fraction, 4),
            "bright_fraction": round(self.bright_fraction, 4),
            "glare_fraction": round(self.glare_fraction, 4),
            "score": round(self.score, 3),
        }


def resize_longest(img: np.ndarray, side: int) -> np.ndarray:
    """Resize so the longest side equals ``side`` (never upsamples)."""
    # Current size.
    h, w = img.shape[:2]
    # Factor that makes the longest side equal to `side`.
    scale = side / max(h, w)
    # Already small enough: never enlarge.
    if scale >= 1.0:
        return img
    # Shrink with area averaging (best quality for downscaling).
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


# The Laplacian responds to edges; a blurry image has weak edges, so low variance.
def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def assess(
    img: np.ndarray,
    blur_threshold: float = 100.0,
    max_dark: float = 0.5,
    max_bright: float = 0.5,
    glare_warn: float = 0.02,
) -> QualityReport:
    """Score a BGR photo and list blocking issues and non-blocking warnings."""
    # Work on a standard-size copy.
    small = resize_longest(img, ANALYSIS_SIDE)
    # Grey version for brightness measures.
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # How sharp the photo is.
    sharp = sharpness(gray)
    # Fraction of pixels darker than 20 (out of 255).
    dark = float(np.mean(gray < 20))
    # Fraction of pixels brighter than 250.
    bright = float(np.mean(gray > 250))

    # HSV colour space: the S channel is colour saturation.
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # Pixels where all three channels are near 255.
    all_saturated = np.all(small >= 250, axis=2)
    # Glare = very bright and almost colourless (a reflection, not white paper with colour).
    glare = float(np.mean(all_saturated & (hsv[..., 1] < 30)))

    # Collect blocking issues and warnings.
    issues: list[str] = []
    warnings: list[str] = []
    # Too blurry to read: reject with advice.
    if sharp < blur_threshold:
        issues.append(
            f"Image is blurry (sharpness {sharp:.0f} < {blur_threshold:.0f}). "
            "Hold the phone steady and retake."
        )
    # Too dark: reject.
    if dark > max_dark:
        issues.append(f"Image is too dark ({dark:.0%} of pixels nearly black). Add light.")
    # Overexposed: reject.
    if bright > max_bright:
        issues.append(f"Image is overexposed ({bright:.0%} of pixels saturated).")
    # Some glare: warn only.
    if glare > glare_warn:
        warnings.append(f"Possible glare on {glare:.1%} of the image; tilt to avoid reflections.")

    # 0..1 summary score: sharpness dominates, exposure and glare subtract.
    # Sharpness part: reaches 1 at twice the blur threshold.
    s_sharp = min(1.0, sharp / (2 * max(blur_threshold, 1e-6)))
    # Exposure part: 1 minus the dark and bright shares.
    s_exposure = max(0.0, 1.0 - dark - bright)
    # Combine: 60% sharpness, 40% exposure, minus up to 0.3 for glare.
    score = max(0.0, 0.6 * s_sharp + 0.4 * s_exposure - min(glare * 5, 0.3))

    # Return all measurements and decisions.
    return QualityReport(sharp, dark, bright, glare, score, issues, warnings)
