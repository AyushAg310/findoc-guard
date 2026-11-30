"""Document boundary detection (FR-CAP-04).

Finds the four corners of the page in a photo.

0. **learned** (Phase 4): if a trained segmentation model is available
   (``FINDOC_SEGMENTER_MODEL``, default ``models/docseg.onnx``), a small U-Net predicts which
   pixels are document; its mask is turned into a quadrilateral and refined on the image edges
   (:mod:`findoc.segment.infer`). Accepted when the mask agrees with the quadrilateral
   (IoU >= ``LEARNED_MIN_AGREEMENT``). Works on backgrounds as bright or busy as the paper.

Otherwise (no model, ``FINDOC_SEGMENTATION=off``, or low agreement), the classical methods are
tried in order, then two fallbacks:

1. **edges**: Canny edge map -> close small gaps -> external contours -> the largest contour
   that simplifies (Douglas-Peucker, ``approxPolyDP``) to a convex quadrilateral.
2. **threshold**: Otsu threshold separates the bright page from a darker background; the
   largest blob is simplified the same way. Works when the page edge is low-contrast but the
   page is brighter than the desk.
3. **min_area_rect**: the minimum-area rotated rectangle around the largest blob, when no
   clean quadrilateral exists (e.g. a corner is folded or hidden).
4. **full_frame**: assume the whole image is the document (flatbed scans, screenshots).

Detection runs on a downscaled copy (``WORK_SIDE`` px) for speed; corners are scaled back.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Detection record.
from dataclasses import dataclass

# OpenCV: edges, contours, thresholds.
import cv2

# NumPy: corner arrays.
import numpy as np

# Detect on an 800-pixel copy (fast; corners are scaled back afterwards).
WORK_SIDE = 800
MIN_AREA_RATIO = 0.15  # a candidate must cover at least 15% of the frame
FULL_FRAME_RATIO = 0.97  # a quad covering more than this is the frame itself
LEARNED_MIN_AGREEMENT = 0.9  # mask vs. quadrilateral IoU needed to trust the learned outline
LEARNED_MIN_AREA = 0.04  # the learned detector may find smaller documents than the classical


# Where the page is and how it was found.
@dataclass
class Detection:
    corners: np.ndarray  # (4, 2) float32, order tl, tr, br, bl, original-image pixels
    # "learned", "edges", "threshold", "min_area_rect" or "full_frame".
    method: str
    coverage: float  # quadrilateral area / image area


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Return 4 points ordered top-left, top-right, bottom-right, bottom-left.

    Top-left has the smallest x+y, bottom-right the largest; top-right has the smallest
    y-x, bottom-left the largest.
    """
    # Four (x, y) points.
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    # x + y for each point.
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    # Pick each corner by the rule above.
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


# Area of the quadrilateral in pixels.
def quad_area(corners: np.ndarray) -> float:
    return float(cv2.contourArea(corners.astype(np.float32)))


def _auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Canny with thresholds set around the median intensity (no manual tuning)."""
    # Median brightness of the image.
    v = float(np.median(gray))
    # Lower threshold: 33% below the median.
    lower = int(max(0, (1.0 - sigma) * v))
    # Upper threshold: 33% above the median.
    upper = int(min(255, (1.0 + sigma) * v))
    # Edge map.
    return cv2.Canny(gray, lower, upper)


def _best_quad(mask: np.ndarray, min_area: float) -> np.ndarray | None:
    # Outer outlines of all white regions.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Try the 5 largest outlines, biggest first.
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        # Too small to be the page: stop (the rest are smaller).
        if cv2.contourArea(c) < min_area:
            break
        # Outline length.
        peri = cv2.arcLength(c, True)
        # Simplify the outline with growing tolerance...
        for eps in (0.02, 0.03, 0.05):
            # ...to a polygon.
            approx = cv2.approxPolyDP(c, eps * peri, True)
            # Four corners and convex: that is the page.
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return approx.reshape(4, 2).astype(np.float32)
    # No four-sided outline found.
    return None


def _largest_blob(mask: np.ndarray, min_area: float) -> np.ndarray | None:
    # Outer outlines.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # None at all.
    if not contours:
        return None
    # The biggest one.
    c = max(contours, key=cv2.contourArea)
    # Too small.
    if cv2.contourArea(c) < min_area:
        return None
    # The smallest rotated rectangle around it.
    return cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)


def _segmenter():  # noqa: ANN202
    # Imported here to keep startup light.
    from findoc.config import get_settings
    from findoc.segment.infer import load_segmenter

    # Settings.
    s = get_settings()
    # Learned detection switched off.
    if s.segmentation == "off":
        return None
    # Load the U-Net (None if the model file is missing).
    return load_segmenter(str(s.segmenter_model))


def find_document(img: np.ndarray) -> Detection:
    """Learned segmentation when a model is available and confident, else classical."""
    # The U-Net, if available.
    seg_model = _segmenter()
    # Try it first.
    if seg_model is not None:
        # Page mask and a four-corner outline fitted to it.
        seg = seg_model.segment(img)
        # Trust it only if the outline matches the mask closely (IoU >= 0.9).
        if seg.corners is not None and seg.agreement >= LEARNED_MIN_AGREEMENT:
            # Image size.
            h, w = img.shape[:2]
            # Corners in standard order.
            corners = order_corners(seg.corners)
            # Share of the image the page covers.
            coverage = quad_area(corners) / float(h * w)
            # Sensible size: use it.
            if LEARNED_MIN_AREA <= coverage <= FULL_FRAME_RATIO:
                return Detection(corners=corners, method="learned", coverage=coverage)
    # Otherwise the classical methods.
    return find_document_classical(img)


def find_document_classical(img: np.ndarray) -> Detection:
    # Original size.
    h, w = img.shape[:2]
    # Shrink factor to WORK_SIDE.
    scale = min(1.0, WORK_SIDE / max(h, w))
    # Smaller working copy.
    small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    # Its size.
    sh, sw = small.shape[:2]
    # Smallest area a page can have.
    min_area = MIN_AREA_RATIO * sh * sw

    # Grey...
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # ...and slightly blurred to reduce noise.
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # 1. Edge-based
    # Edge map.
    edges = _auto_canny(gray)
    # 5x5 square for closing gaps.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    # Close small gaps in the page outline.
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    # Look for a four-sided outline.
    quad, method = _best_quad(edges, min_area), "edges"

    # 2. Threshold-based (bright page on darker background)
    if quad is None:
        # Otsu picks the threshold that best separates bright paper from the background.
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Remove small specks.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        # Four-sided outline of the bright region.
        quad, method = _best_quad(mask, min_area), "threshold"
        # 3. Rotated rectangle around the largest blob
        if quad is None:
            quad, method = _largest_blob(mask, min_area), "min_area_rect"

    # 4. Whole frame
    if quad is None:
        # Use the whole image as the page.
        quad = np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]], np.float32)
        method = "full_frame"

    # Scale corners back to the original size and order them.
    corners = order_corners(quad / scale)
    # Share of the image covered.
    coverage = quad_area(corners) / float(h * w)
    # A quad covering nearly everything is really the frame.
    if method != "full_frame" and coverage > FULL_FRAME_RATIO:
        method = "full_frame"  # the "page" is the whole image: a scan or a uniform frame
    # Result.
    return Detection(corners=corners, method=method, coverage=min(coverage, 1.0))


def draw_detection(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Return a copy of ``img`` with the detected quadrilateral and corner labels drawn."""
    # Draw on a copy.
    out = img.copy()
    # Line thickness scaled to the image size.
    thickness = max(2, round(max(img.shape[:2]) / 400))
    # Corners shaped for polylines.
    pts = corners.astype(np.int32).reshape(-1, 1, 2)
    # Green outline.
    cv2.polylines(out, [pts], True, (0, 200, 0), thickness)
    # Red dot and label at each corner.
    for label, (x, y) in zip(("TL", "TR", "BR", "BL"), corners, strict=True):
        cv2.circle(out, (int(x), int(y)), thickness * 4, (0, 0, 255), -1)
        cv2.putText(
            out,
            label,
            (int(x) + 8, int(y) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            thickness * 0.5,
            (0, 0, 255),
            thickness,
        )
    return out
