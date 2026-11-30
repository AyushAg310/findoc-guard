"""Phase 5 pipeline stage: 3D reconstruction and flattening of video input.

Runs after tracking. On success the page is flattened from its 3D shape (``doc.flat``,
``doc.flattening = "3d"``) and the 2D rectification of Phase 1 is skipped; the cheque stages
then run on the 3D-flattened page. Otherwise (too few keyframes, SfM failure, or a page that is
flat anyway) the reason is recorded and the 2D path runs as before.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# NumPy: picking evenly spaced keyframes, corner arrays.
import numpy as np

# Settings: whether 3D is on, and the camera focal length guess.
from findoc.config import get_settings

# The full 3D routine: structure from motion, surface fitting, flattening.
from findoc.recon3d.pipeline import flatten_document

# Document object and the photo/video input kind.
from findoc.types import Document, InputKind

# Use at most this many views (best frame + keyframes): more is slower with little gain.
MAX_VIEWS = 10


def recon3d_stage(doc: Document) -> Document:
    # 3D needs a video, a chosen best frame and its page corners; otherwise skip.
    if doc.kind is not InputKind.VIDEO or doc.original is None or doc.corners is None:
        return doc
    # The user (or config) can switch 3D off entirely.
    if get_settings().recon3d == "off":
        return doc
    # keyframes (at most MAX_VIEWS, evenly spread) plus the best frame as the reference view
    # Pair each keyframe's info with its image.
    kf = list(zip(doc.keyframes, doc.keyframe_images, strict=False))
    # Drop the best frame from the list; it is added separately as view 0.
    kf = [p for p in kf if p[0].frame != doc.best_frame]
    # Too many keyframes: keep MAX_VIEWS - 1 of them, evenly spread through the video.
    if len(kf) > MAX_VIEWS - 1:
        pick = np.linspace(0, len(kf) - 1, MAX_VIEWS - 1).round().astype(int)
        kf = [kf[i] for i in pick]
    # View list: the best frame first (reference), then the keyframe images.
    images = [doc.original] + [img for _, img in kf]
    # All views must have the same size (one camera); otherwise give up on 3D.
    if any(img.shape != doc.original.shape for img in images):
        doc.recon3d = {"ok": False, "reason": "keyframes differ in size from the best frame"}
        return doc
    # Page corners in the reference view, as float32 for OpenCV.
    quad = np.array(doc.corners, np.float32)
    # Run reconstruction and flattening; view 0 is the reference.
    result = flatten_document(images, 0, quad, focal_guess=get_settings().focal_px)
    # Frame numbers of the views used, for the report.
    frames = [doc.best_frame] + [k.frame for k, _ in kf]
    # Store the outcome and all its statistics in the report.
    doc.recon3d = {"ok": result.ok, "reason": result.reason, "frames": frames, **result.stats}
    # Success: use the 3D-flattened page from now on.
    if result.ok and result.flat is not None:
        # The flat page that later stages read.
        doc.flat = result.flat
        # Tells the 2D rectify stage to skip.
        doc.flattening = "3d"
        # Pixel maps (flat -> photo) so evidence can be drawn back on the photo.
        doc.flat_map = (result.map_x, result.map_y)
        # Keep the full result (point cloud, cameras) for the 3D viewer.
        doc.recon = result
        # Human-readable summary of what 3D did.
        doc.messages.append(
            f"3D: {result.stats['registered']}/{result.stats['views']} views, "
            f"{result.stats['doc_points']} page points, bend {result.stats['planarity']:.1%} of "
            f"the diagonal; page flattened from 3D (ARAP stretch {result.stats['stretch']:.2%})"
        )
    # Failure (or the page is flat anyway): keep any reconstruction for display, note why.
    else:
        doc.recon = result if result.rec is not None else None
        doc.messages.append(f"3D: {result.reason}")
    # Continue the pipeline (2D rectify runs if 3D did not flatten).
    return doc
