"""Phase 1 pipeline stages: quality gate, detection, rectification, enhancement.

Each function has the stage signature ``(Document) -> Document`` and is registered in
:func:`findoc.pipeline.default_pipeline`.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# OpenCV: polygon area.
import cv2

# NumPy: corner arrays.
import numpy as np

# Settings: blur threshold, minimum coverage.
from findoc.config import get_settings

# Finds the page's four corners in a photo.
from findoc.preprocess.detect import find_document

# Removes shadows and uneven lighting.
from findoc.preprocess.illumination import normalize_illumination

# Blur / exposure / glare checks.
from findoc.preprocess.quality import assess

# Perspective warp to a front-on page.
from findoc.preprocess.rectify import warp_document

# Document object and status values.
from findoc.types import Document, Status


def _require_image(doc: Document) -> bool:
    """Stages need an image: a photo, or the best video frame chosen by the track stage."""
    # True when there is an image to work on.
    return doc.original is not None


def quality_stage(doc: Document) -> Document:
    # Nothing to check without an image.
    if not _require_image(doc):
        return doc
    # Current settings.
    s = get_settings()
    # Measure sharpness, exposure and glare.
    report = assess(doc.original, blur_threshold=s.blur_threshold)
    # Save the measurements in the quality report.
    doc.quality.update(report.as_dict())
    # Soft warnings (e.g. "slightly dark") are shown but do not stop processing.
    doc.messages.extend(report.warnings)
    # Hard problems (e.g. too blurry) reject the image with the reasons.
    if not report.acceptable:
        doc.status = Status.REJECTED_QUALITY
        doc.messages.extend(report.issues)
    return doc


def detect_stage(doc: Document) -> Document:
    # Nothing to detect without an image.
    if not _require_image(doc):
        return doc
    if doc.detection_method == "tracked" and doc.corners is not None:
        # Video: the tracker already located the document in the best frame.
        h, w = doc.original.shape[:2]
        # Area of the tracked quadrilateral.
        area = cv2.contourArea(np.array(doc.corners, dtype=np.float32))
        # Coverage = fraction of the frame the page fills.
        doc.quality["coverage"] = round(area / (w * h), 4)
        return doc
    # Photo: find the page (U-Net if available, else classical edge methods).
    det = find_document(doc.original)
    # Store the four corners (rounded) as plain lists for JSON.
    doc.corners = det.corners.round(2).tolist()
    # Which method found them (segmentation, contour, full_frame...).
    doc.detection_method = det.method
    # How much of the photo the page fills.
    doc.quality["coverage"] = round(det.coverage, 4)

    # No boundary found: carry on using the whole photo as the page.
    if det.method == "full_frame":
        doc.messages.append("No page boundary found; treating the whole image as the document.")
    # Page too small in the frame: text would be unreadable, so ask for a retake.
    elif det.coverage < get_settings().min_coverage:
        doc.status = Status.REJECTED_QUALITY
        doc.messages.append(
            f"Document fills only {det.coverage:.0%} of the frame. Move closer and retake."
        )
    return doc


def rectify_stage(doc: Document) -> Document:
    # Needs an image and the page corners.
    if not _require_image(doc) or doc.corners is None:
        return doc
    if doc.flattening == "3d" and doc.flat is not None:  # already flattened from 3D (Phase 5)
        return doc
    # 2D flattening: warp the page corners to a rectangle.
    flat, homography = warp_document(doc.original, np.array(doc.corners, dtype=np.float32))
    # The flat page used by all later stages.
    doc.flat = flat
    # Keep the homography (photo -> flat) to map evidence back to the photo.
    doc.homography = homography.round(8).tolist()
    # Report the page size and how the corners were found.
    h, w = flat.shape[:2]
    doc.messages.append(f"Flattened page: {w}x{h}px ({doc.detection_method})")
    return doc


def enhance_stage(doc: Document) -> Document:
    # Needs a flat page.
    if doc.flat is None:
        return doc
    # A lighting-corrected copy for OCR and display (the original flat page is kept).
    doc.enhanced = normalize_illumination(doc.flat)
    return doc
