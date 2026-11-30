"""Visual outputs for video input: keyframe contact sheet and annotated tracking video."""

# Postpone evaluation of type hints.
from __future__ import annotations

# Path for the output video file.
from pathlib import Path

# OpenCV: resizing, drawing text and lines, writing video.
import cv2

# NumPy: image arrays.
import numpy as np

# The Document carries the frames, track and keyframes.
from findoc.types import Document


def contact_sheet(
    images: list[np.ndarray], labels: list[str], cols: int = 4, width: int = 360
) -> np.ndarray:
    """Grid of thumbnails with a label on each."""
    # Nothing to show: return a small white strip.
    if not images:
        return np.full((60, width, 3), 255, np.uint8)
    # Resized, labelled thumbnails.
    thumbs = []
    for img, label in zip(images, labels, strict=True):
        # Original size.
        h, w = img.shape[:2]
        # Shrink to the thumbnail width, keeping the aspect ratio (AREA is best for shrinking).
        t = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        # Draw the label twice: a thick black outline, then white text on top (readable anywhere).
        cv2.putText(t, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(t, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        thumbs.append(t)
    # Tallest thumbnail.
    th = max(t.shape[0] for t in thumbs)
    # Pad every thumbnail at the bottom with white so they all have the same height.
    thumbs = [
        cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for t in thumbs
    ]
    # Fill the last row with blank white tiles so every row has `cols` tiles.
    while len(thumbs) % cols:
        thumbs.append(np.full_like(thumbs[0], 255))
    # Join tiles side by side into rows...
    rows = [np.hstack(thumbs[i : i + cols]) for i in range(0, len(thumbs), cols)]
    # ...and stack the rows vertically.
    return np.vstack(rows)


def keyframe_sheet(doc: Document) -> np.ndarray:
    # Keyframe images with the tracked page outline drawn on.
    images = []
    for kf, img in zip(doc.keyframes, doc.keyframe_images, strict=False):
        # Draw on a copy so the stored keyframe stays clean.
        out = img.copy()
        # Green closed polygon through the four tracked corners.
        cv2.polylines(out, [np.array(kf.corners, np.int32).reshape(-1, 1, 2)], True, (0, 220, 0), 4)
        images.append(out)
    # Label: frame number, sharpness and how much the view changed since the last keyframe.
    labels = [f"#{k.frame}  sharp {k.sharpness:.0f}  dv {k.view_change:.3f}" for k in doc.keyframes]
    # Lay them out as a grid.
    return contact_sheet(images, labels[: len(images)])


def write_tracking_video(doc: Document, path: Path) -> Path:
    """The tracking-size frames with the tracked outline; keyframes green, best frame blue,
    other frames yellow, lost frames marked."""
    # Nothing to write if the document is not a video.
    if not doc.frames:
        raise ValueError("No video frames in this document")
    # Corners are stored at full resolution; frames are at tracking size, so scale them.
    scale = doc.video.get("scale", 1.0)
    # Frame numbers that are keyframes, for fast lookup.
    keys = {k.frame for k in doc.keyframes}
    # Playback rate: the original fps divided by the frame step we kept.
    fps = doc.video.get("fps", 30.0) / max(doc.video.get("stride", 1), 1)
    # Frame size for the writer.
    h, w = doc.frames[0].shape[:2]
    # Make sure the output folder exists.
    path.parent.mkdir(parents=True, exist_ok=True)
    # MP4 video writer.
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    # One output frame per tracked frame.
    for frame, tf in zip(doc.frames, doc.track, strict=False):
        out = frame.copy()
        # Draw the outline only if the page was tracked in this frame.
        if tf.corners is not None:
            # Blue (BGR) for the best frame...
            if tf.frame == doc.best_frame:
                colour = (255, 120, 0)
            # ...green for keyframes...
            elif tf.frame in keys:
                colour = (0, 220, 0)
            # ...yellow for the rest.
            else:
                colour = (0, 220, 255)
            # Scale corners to tracking size and shape them for polylines.
            pts = (np.array(tf.corners) * scale).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], True, colour, 3)
        # Short tag for special frames.
        tag = "BEST" if tf.frame == doc.best_frame else "KEY" if tf.frame in keys else ""
        # Frame number, sharpness, number of tracked points and the tag.
        label = f"#{tf.frame} sharp {tf.sharpness:.0f} tracks {tf.tracks} {tag}"
        # Mark frames where tracking lost the page.
        if tf.corners is None:
            label += " LOST"
        # Outlined white text, as in the contact sheet.
        cv2.putText(out, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(out, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        # Append the frame to the video.
        writer.write(out)
    # Finish and close the file.
    writer.release()
    return path
