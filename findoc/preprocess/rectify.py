"""Perspective correction (FR-CAP-04).

A flat page photographed at an angle is related to its front-on view by a **homography**:
a 3x3 matrix H that maps each image point (x, y, 1) to page coordinates up to scale.
Four point correspondences (the page corners) determine H exactly
(``cv2.getPerspectiveTransform``), and ``cv2.warpPerspective`` resamples the image.

The homography is kept in the result: later phases use it to map boxes and evidence
between the original photo and the flat page (the 2D version of the Phase 5
correspondence map).
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# OpenCV: homography estimation and image warping.
import cv2

# NumPy: point arrays and vector lengths.
import numpy as np


def output_size(corners: np.ndarray) -> tuple[int, int]:
    """Width and height of the flat page, from the longer of each pair of opposite edges."""
    # Corners are ordered top-left, top-right, bottom-right, bottom-left.
    tl, tr, br, bl = corners
    # Width: the longer of the top edge and the bottom edge (keeps the most detail).
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    # Height: the longer of the left edge and the right edge.
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    # Round to whole pixels and never return a zero size.
    return max(1, round(width)), max(1, round(height))


def warp_document(img: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the flattened page and the homography (original -> flat)."""
    # Size of the output page.
    w, h = output_size(corners)
    # Where the four corners should land: the corners of a w x h rectangle, same order.
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    # The 3x3 homography that maps the photo's page corners to that rectangle.
    homography = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    # Resample the photo through the homography to get the front-on page.
    flat = cv2.warpPerspective(
        # Bicubic interpolation keeps text sharp; edge pixels are repeated outside the photo.
        img,
        homography,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    # Return both: the homography lets later steps map boxes back to the photo.
    return flat, homography


def map_points(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Apply a homography to an (N, 2) array of points."""
    # OpenCV wants points shaped (N, 1, 2) as float32.
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    # Multiply by H, divide by the third coordinate, and return as (N, 2).
    return cv2.perspectiveTransform(pts, homography).reshape(-1, 2)
