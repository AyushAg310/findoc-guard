"""Input loading helpers."""

# Postpone evaluation of type hints.
from __future__ import annotations

# File paths.
from pathlib import Path

# OpenCV: image decoding/encoding and video reading.
import cv2

# NumPy: byte buffers and arrays.
import numpy as np

# IMAGE or VIDEO.
from findoc.types import InputKind

# File extensions treated as photos...
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
# ...and as videos.
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def detect_kind(path: Path) -> InputKind:
    # Lower-case extension, e.g. ".jpg".
    ext = path.suffix.lower()
    # Photo.
    if ext in IMAGE_EXTS:
        return InputKind.IMAGE
    # Video.
    if ext in VIDEO_EXTS:
        return InputKind.VIDEO
    # Anything else is refused.
    raise ValueError(f"Unsupported file type: {ext}")


def load_image(path: Path) -> np.ndarray:
    """Read an image as BGR uint8. Works with non-ASCII Windows paths."""
    # Read raw bytes with NumPy (cv2.imread fails on non-ASCII Windows paths).
    data = np.fromfile(str(path), dtype=np.uint8)
    # Decode the bytes into a colour image.
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    # Not a valid image file.
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img


def save_image(path: Path, img: np.ndarray) -> None:
    # Create the folder if needed.
    path.parent.mkdir(parents=True, exist_ok=True)
    # Encode in the format given by the extension (PNG by default).
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    # Encoding failed.
    if not ok:
        raise ValueError(f"Could not encode image: {path}")
    # Write the bytes (again safe for non-ASCII paths).
    buf.tofile(str(path))


def video_info(path: Path) -> dict[str, float]:
    """Frame count, fps and size of a video file."""
    # Open the video.
    cap = cv2.VideoCapture(str(path))
    # Could not open (missing codec or bad file).
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    # Basic properties; fps falls back to 30 if the file does not say.
    info = {
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)) or 30.0,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    # Close the file.
    cap.release()
    return info


def read_video(
    path: Path, max_frames: int = 180, max_side: int = 960
) -> tuple[list[np.ndarray], list[int], float]:
    """First pass: read frames for tracking, streaming so memory stays bounded.

    Every ``stride``-th frame is kept (stride chosen so at most ``max_frames`` are kept) and
    downscaled so the longest side is at most ``max_side``. Returns (frames, original frame
    numbers, scale), where scale = tracking size / original size.
    """
    # Frame count, fps and size.
    info = video_info(path)
    # Some files report 0 frames; then assume max_frames.
    total = info["frames"] if info["frames"] > 0 else max_frames
    # Keep every stride-th frame so at most max_frames are kept.
    stride = max(1, int(np.ceil(total / max_frames)))
    # Shrink factor so the longest side is at most max_side (never enlarge).
    scale = min(1.0, max_side / max(info["width"], info["height"], 1))
    # Open the video for reading.
    cap = cv2.VideoCapture(str(path))
    # Kept frames, their original frame numbers, and the frame counter.
    frames, numbers, i = [], [], 0
    # Read until we have enough frames.
    while len(frames) < max_frames:
        # grab() advances one frame without decoding it (fast).
        ok = cap.grab()
        # End of video.
        if not ok:
            break
        # Only decode the frames we keep.
        if i % stride == 0:
            # Decode the grabbed frame.
            ok, frame = cap.retrieve()
            # Decoding failed: stop.
            if not ok:
                break
            # Shrink for tracking.
            if scale < 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            # Keep the frame and its number.
            frames.append(frame)
            numbers.append(i)
        # Next frame number.
        i += 1
    # Close the file.
    cap.release()
    # Nothing readable.
    if not frames:
        raise ValueError(f"No frames could be read from {path}")
    # Frames, their numbers, and the scale.
    return frames, numbers, scale


def read_frames(path: Path, numbers: list[int]) -> dict[int, np.ndarray]:
    """Second pass: read selected frames at full resolution (sequential grab, no seeking,
    because seeking is unreliable for many phone codecs)."""
    # Frame numbers to fetch.
    wanted = set(numbers)
    # Frame number -> full-resolution image.
    out: dict[int, np.ndarray] = {}
    # Open the video again.
    cap = cv2.VideoCapture(str(path))
    # Frame counter.
    i = 0
    # Stop once every wanted frame has been read.
    while wanted - out.keys():
        # End of video.
        if not cap.grab():
            break
        # Decode only wanted frames.
        if i in wanted:
            ok, frame = cap.retrieve()
            # Store it if decoding worked.
            if ok:
                out[i] = frame
        # Next frame.
        i += 1
    # Close the file.
    cap.release()
    return out
