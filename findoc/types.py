"""Core data types shared across pipeline stages.

Every stage reads a :class:`Document` and adds its results to it, so stages can be
added phase by phase without changing earlier ones.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Enum for fixed sets of values.
from enum import Enum

# Input file path.
from pathlib import Path

# Any: values of any type.
from typing import Any

# NumPy: image arrays held by the Document.
import numpy as np

# Pydantic: typed records that validate and turn into JSON.
from pydantic import BaseModel, ConfigDict, Field


# Photo or video. (str, Enum) so it is stored as plain text in JSON.
class InputKind(str, Enum):
    IMAGE = "image"
    VIDEO = "video"


# What kind of document it is.
class DocType(str, Enum):
    UNKNOWN = "unknown"
    CHEQUE = "cheque"
    INVOICE = "invoice"
    RECEIPT = "receipt"


# Overall outcome of processing.
class Status(str, Enum):
    # Processed normally.
    OK = "ok"
    # Stopped early: the capture was not good enough (with reasons).
    REJECTED_QUALITY = "rejected_quality"
    # A stage raised an error.
    FAILED = "failed"


# Axis-aligned box: top-left (x0, y0), bottom-right (x1, y1).
class BBox(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class ExtractedField(BaseModel):
    """A field extracted from a document (payee, amount, GSTIN, ...)."""

    name: str
    value: str  # text as read (cleaned)
    raw: str = ""  # OCR output before cleaning
    normalized: str | None = None  # validated canonical value, None if invalid/unreadable
    method: str | None = None  # how it was read, e.g. "compact" for re-spaced date boxes
    # How sure the OCR was (0..1).
    confidence: float = 0.0
    bbox: BBox | None = None  # in template coordinates for cheques


class OcrWord(BaseModel):
    """One word or line recognised by OCR, in flat-page pixel coordinates."""

    text: str
    confidence: float
    bbox: BBox


# The outcome of one check (rule, tamper, duplicate, signature...).
class CheckResult(BaseModel):
    # Check name, e.g. "AMOUNT_MISMATCH".
    id: str
    # True when it found a problem.
    fired: bool
    # How bad the problem is (0..1).
    severity: float = 0.0
    # How sure the check is (0..1).
    confidence: float = 0.0
    # Plain-language explanation for the reviewer.
    reason: str = ""
    # Supporting values (amounts, dates, inliers...).
    evidence: dict[str, Any] = Field(default_factory=dict)


class TrackedFrame(BaseModel):
    """Per-frame tracking result (video input). Corners are in original-video pixels."""

    frame: int  # frame number in the source video
    corners: list[list[float]] | None  # None = document lost in this frame
    # Number of points tracked in this frame.
    tracks: int
    # How far the page moved since the previous frame.
    motion_px: float
    # Sharpness of the frame.
    sharpness: float
    # Whole page inside the frame.
    in_frame: bool


# A frame chosen for 3D reconstruction.
class Keyframe(BaseModel):
    # Frame number.
    frame: int
    # Its sharpness.
    sharpness: float
    view_change: float  # projective shape change from the previous keyframe
    # Page corners in that frame.
    corners: list[list[float]]


# What happened in one pipeline stage.
class StageLog(BaseModel):
    # Stage name.
    stage: str
    # Time taken in milliseconds.
    ms: float
    # False if it raised an error.
    ok: bool = True
    # The error message, if any.
    note: str = ""


class Document(BaseModel):
    """Mutable state passed through the pipeline."""

    # Allow NumPy arrays as fields.
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Input file.
    source: Path
    # Photo or video.
    kind: InputKind
    # Cheque, invoice, receipt or unknown.
    doc_type: DocType = DocType.UNKNOWN
    # OK until something rejects or fails it.
    status: Status = Status.OK

    # Images are kept out of the JSON result (exclude=True)
    # The photo, or the best video frame.
    original: np.ndarray | None = Field(default=None, exclude=True)
    # The flattened page.
    flat: np.ndarray | None = Field(default=None, exclude=True)
    # The flattened page with lighting corrected.
    enhanced: np.ndarray | None = Field(default=None, exclude=True)

    # Geometry (Phase 1): page corners in the original image (tl, tr, br, bl) and the
    # 3x3 homography that maps original pixels to flat-page pixels.
    corners: list[list[float]] | None = None
    homography: list[list[float]] | None = None
    # How the corners were found.
    detection_method: str | None = None

    # Template matching (Phase 2): which cheque template, and flat-page -> template homography
    template_id: str | None = None
    template_homography: list[list[float]] | None = None
    # The cheque warped into its template's frame.
    registered: np.ndarray | None = Field(default=None, exclude=True)

    # Video (Phase 3): tracked frames (downscaled, for tracking), the per-frame track, the
    # keyframes chosen for 3D reconstruction (full-resolution images kept for Phase 5) and the
    # best frame, which becomes ``original`` for the 2D stages.
    frames: list[np.ndarray] | None = Field(default=None, exclude=True)
    frame_numbers: list[int] = Field(default_factory=list)
    video: dict[str, float] = Field(default_factory=dict)
    track: list[TrackedFrame] = Field(default_factory=list)
    tracking: dict[str, float] = Field(default_factory=dict)
    keyframes: list[Keyframe] = Field(default_factory=list)
    keyframe_images: list[np.ndarray] = Field(default_factory=list, exclude=True)
    best_frame: int | None = None

    # 3D (Phase 5): how the flat page was made ("homography" or "3d"), reconstruction summary,
    # and the correspondence map flat page -> best frame (map_x, map_y), kept out of the JSON
    flattening: str = "homography"
    recon3d: dict[str, Any] = Field(default_factory=dict)
    flat_map: tuple[np.ndarray, np.ndarray] | None = Field(default=None, exclude=True)
    recon: Any = Field(default=None, exclude=True)

    # Quality and other measurements.
    quality: dict[str, float] = Field(default_factory=dict)
    # OCR words (full-page OCR).
    words: list[OcrWord] = Field(default_factory=list)
    # OCR text in reading order.
    full_text: str = ""
    # Extracted fields.
    fields: list[ExtractedField] = Field(default_factory=list)
    # Invoice line items (Phase 7): raw text per column plus their normalised values
    line_items: list[dict[str, Any]] = Field(default_factory=list)
    # Every check's result.
    checks: list[CheckResult] = Field(default_factory=list)
    # Final 0-100 score.
    risk_score: int | None = None
    # Phase 6: band (low / medium / high), what forced it, and each fired check's contribution
    risk: dict[str, Any] = Field(default_factory=dict)
    # Tamper heatmap on the flat page ([0, 1]), computed on the original capture and mapped
    tamper_map: np.ndarray | None = Field(default=None, exclude=True)
    # Per-stage log.
    stages: list[StageLog] = Field(default_factory=list)
    # Human-readable messages for the user.
    messages: list[str] = Field(default_factory=list)

    def result(self) -> dict[str, Any]:
        """JSON-serialisable result (images excluded)."""
        # Convert to plain JSON-friendly data (arrays are excluded).
        return self.model_dump(mode="json")
