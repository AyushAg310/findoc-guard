"""Phase 3 pipeline stages: read video, track the document, choose keyframes and best frame.

After :func:`track_stage`, ``doc.original`` is the best frame at full resolution and
``doc.corners`` its tracked document outline, so the Phase 1-2 stages (quality, rectify,
align, fields, rules) run on video exactly as they do on a photo.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Timing the tracker.
import time

# NumPy: averages and corner arrays.
import numpy as np

# Settings: frame limits and keyframe thresholds.
from findoc.config import get_settings

# Video reading (two passes).
from findoc.io import read_frames, read_video, video_info

# Picks keyframes and the best frame.
from findoc.track.keyframes import select_keyframes

# KLT optical-flow tracker.
from findoc.track.klt import MIN_FOR_HOMOGRAPHY, TrackResult, track_document

# Document and its video-related records.
from findoc.types import Document, InputKind, Keyframe, Status, TrackedFrame


def video_load_stage(doc: Document) -> Document:
    # Photos skip this stage.
    if doc.kind is not InputKind.VIDEO:
        return doc
    # Settings.
    s = get_settings()
    # Size, fps and frame count.
    info = video_info(doc.source)
    # First pass: small frames for tracking.
    frames, numbers, scale = read_video(doc.source, s.video_max_frames, s.video_track_side)
    # Store them and their original frame numbers.
    doc.frames, doc.frame_numbers = frames, numbers
    # How many frames apart the kept frames are.
    stride = numbers[1] - numbers[0] if len(numbers) > 1 else 1
    # Video info for the report.
    doc.video = info | {"used": len(frames), "stride": stride, "scale": round(scale, 6)}
    # Summary message.
    doc.messages.append(
        f"Loaded video {info['width']}x{info['height']} @ {info['fps']:.0f} fps, "
        f"{len(frames)} frames for tracking (every {stride}), scale {scale:.2f}"
    )
    return doc


def rejection_reasons(result: TrackResult) -> list[str]:
    """Explain why no frame was usable, most fundamental cause first."""
    # Per-frame tracking results.
    frames = result.frames
    # Frames where the page was located.
    found = [f for f in frames if f.corners is not None]
    # Always start with the general reason.
    reasons = ["No usable frame: none was sharp with the whole document in view."]
    # Too few tracked points on average: the page has no texture.
    if found and np.mean([f.n_tracks for f in frames]) < MIN_FOR_HOMOGRAPHY:
        reasons.append(
            "The document has too little detail to track (a blank page has nothing for optical "
            "flow to follow). Film a cheque or a page with printed text."
        )
    # The page never fits fully in the frame.
    if result.start_problem == "partial" or (found and not any(f.in_frame for f in found)):
        reasons.append(
            "The document never fits fully inside the frame. Hold the phone farther away so all "
            "four corners and a little background are visible."
        )
    # Portrait vs landscape hint for cheques.
    if result.start_problem == "partial":
        reasons.append(
            "For a cheque, hold the phone in landscape (sideways): a cheque is about twice as wide "
            "as it is tall, so in portrait it rarely fits."
        )
    # The page was never found at all.
    elif not found:
        reasons.append(
            "No document outline was found. Use a background that contrasts with the paper."
        )
    # Nothing specific found: most likely blur.
    if len(reasons) == 1:
        reasons.append("Most frames are blurred. Move the phone slowly and keep it steady.")
    # Reasons, most fundamental first.
    return reasons


def _round(c: np.ndarray, inv_scale: float) -> list[list[float]]:
    # Scale tracking-size corners back to full resolution and round.
    return (c * inv_scale).round(2).tolist()


def track_stage(doc: Document) -> Document:
    # Only videos with frames.
    if doc.kind is not InputKind.VIDEO or not doc.frames:
        return doc
    # Settings.
    s = get_settings()
    # Factor from tracking size to full size.
    inv = 1.0 / doc.video.get("scale", 1.0)
    # Start the timer.
    t0 = time.perf_counter()
    # Track the page through every frame.
    result = track_document(doc.frames)
    # Milliseconds per frame.
    ms = (time.perf_counter() - t0) * 1000 / len(doc.frames)
    # Pick keyframes (views that differ enough) and the best frame.
    sel = select_keyframes(
        result, min_view_change=s.keyframe_min_view_change, max_keyframes=s.keyframe_max
    )
    # Original frame numbers.
    num = doc.frame_numbers
    # Per-frame record for the report and the tracking video.
    doc.track = [
        TrackedFrame(
            frame=num[f.index],
            corners=None if f.corners is None else _round(f.corners, inv),
            tracks=f.n_tracks,
            motion_px=round(f.motion_px * inv, 2),
            sharpness=round(f.sharpness, 1),
            in_frame=f.in_frame,
        )
        for f in result.frames
    ]
    # Frame index -> its tracking result.
    by_index = {f.index: f for f in result.frames}
    # Keyframe records with full-resolution corners.
    doc.keyframes = [
        Keyframe(
            frame=num[k.index],
            sharpness=round(k.sharpness, 1),
            view_change=round(k.view_change, 5),
            corners=_round(by_index[k.index].corners, inv),  # type: ignore[arg-type]
        )
        for k in sel.keyframes
    ]
    # Tracking statistics for the report.
    doc.tracking = {
        "ms_per_frame": round(ms, 2),
        "lost": result.lost,
        "redetections": result.redetections,
        "reacquisitions": result.reacquisitions,
        "snaps": result.snaps,
        "usable": sel.usable,
        "keyframes": len(sel.keyframes),
        "view_threshold": round(sel.min_view_change, 5),
        "mean_tracks": round(float(np.mean([f.n_tracks for f in result.frames])), 1),
    }
    # No usable frame: reject with the reasons.
    if sel.best is None:
        doc.status = Status.REJECTED_QUALITY
        doc.messages.extend(rejection_reasons(result))
        return doc

    # Frame number of the best frame.
    doc.best_frame = num[sel.best]
    # Best frame plus all keyframes.
    wanted = sorted({doc.best_frame, *(k.frame for k in doc.keyframes)})
    # Second pass: read those frames at full resolution.
    full = read_frames(doc.source, wanted)
    # Full-resolution keyframes (for 3D).
    doc.keyframe_images = [full[k.frame] for k in doc.keyframes if k.frame in full]
    # The best frame becomes the "photo" for the rest of the pipeline.
    doc.original = full.get(doc.best_frame)
    if doc.original is None:  # second pass failed; fall back to the tracking-size frame
        # Use the small frame...
        doc.original = doc.frames[sel.best]
        # ...whose corners need no scaling.
        inv = 1.0
    # Page corners in the best frame.
    doc.corners = _round(by_index[sel.best].corners, inv)  # type: ignore[arg-type]
    # Tells detect_stage the corners are already known.
    doc.detection_method = "tracked"
    # Summary.
    doc.messages.append(
        f"Tracked {len(result.frames) - result.lost}/{len(result.frames)} frames "
        f"({ms:.1f} ms/frame); {len(doc.keyframes)} keyframes; best frame #{doc.best_frame}"
    )
    return doc
