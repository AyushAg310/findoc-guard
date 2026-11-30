"""Camera calibration from a printed checkerboard (Zhang's method).

3D reconstruction from a phone video is much more accurate when the camera's **focal length** is
known: estimating it from the video itself is ill-conditioned for a nearly flat scene (see the
Phase 5 guide). A phone's focal length (in pixels, at a given video resolution) does not change,
so it only needs measuring once.

**Zhang's method.** A checkerboard is a plane with known geometry: its inner corners lie on a
regular grid. Each photo of it gives a homography from the board to the image, H = K [r1 r2 t]
(the same plane-induced homography used throughout). Because r1 and r2 are orthonormal, every
homography gives two equations on K; with several views at different angles, K follows, then
the poses, and finally everything (plus lens distortion) is refined by minimising the
reprojection error (``cv2.calibrateCamera``).

Use: print a checkerboard (``--board`` = inner corners, e.g. 9x6 for a 10x7-square board), film
it for ~10 s from different angles at the same resolution you use for documents, then
``findoc calibrate board.mp4 --save``.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# dataclass for the calibration result.
from dataclasses import dataclass

# Paths for the video/folder and the .env file.
from pathlib import Path

# OpenCV: checkerboard detection and camera calibration.
import cv2

# NumPy: matrices.
import numpy as np


# Result of calibrating the phone camera.
@dataclass
class Calibration:
    # 3x3 camera matrix (focal lengths and image centre).
    K: np.ndarray
    # Lens distortion coefficients.
    dist: np.ndarray
    # Average reprojection error in pixels (lower = better fit).
    rms_px: float
    size: tuple[int, int]  # (width, height) of the images
    # Number of images used.
    views: int

    # Single focal length: average of fx and fy.
    @property
    def focal_px(self) -> float:
        return float((self.K[0, 0] + self.K[1, 1]) / 2)

    # Horizontal field of view in degrees, from width and focal length.
    @property
    def hfov_deg(self) -> float:
        return float(np.degrees(2 * np.arctan(self.size[0] / (2 * self.K[0, 0]))))


def board_points(board: tuple[int, int], square: float = 1.0) -> np.ndarray:
    # Inner corners across and down.
    cols, rows = board
    # One 3D point per corner, all on the plane Z = 0.
    g = np.zeros((rows * cols, 3), np.float32)
    # x, y on a regular grid spaced by the square size.
    g[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    # Known 3D positions of the corners.
    return g


def find_corners(gray: np.ndarray, board: tuple[int, int]) -> np.ndarray | None:
    # Find the inner corners of the checkerboard (adaptive threshold copes with uneven light).
    ok, corners = cv2.findChessboardCorners(
        gray, board, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    # Board not fully visible in this image.
    if not ok:
        return None
    # Stop refining after 30 iterations or a 0.001-pixel change.
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    # Refine each corner to sub-pixel accuracy.
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)


def calibrate(
    images: list[np.ndarray], board: tuple[int, int] = (9, 6), max_views: int = 30
) -> Calibration:
    """Calibrate from images (BGR or gray) showing the checkerboard. Raises ValueError if fewer
    than 4 views show the whole board."""
    # 3D board points and their 2D image positions, per usable view.
    obj, img = [], []
    # Image size (width, height).
    size = None
    # Look for the board in every image.
    for im in images:
        # Grey version.
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
        # Remember the image size.
        size = (gray.shape[1], gray.shape[0])
        # Corners in this image, or None.
        c = find_corners(gray, board)
        # Use only images where the whole board was found.
        if c is not None:
            obj.append(board_points(board))
            img.append(c)
    # Too few views to calibrate reliably.
    if len(obj) < 4 or size is None:
        raise ValueError(
            f"checkerboard found in {len(obj)} images; need at least 4 (board {board})"
        )
    if len(obj) > max_views:  # evenly spaced subset keeps calibration fast
        # Keep max_views evenly spread views.
        pick = np.linspace(0, len(obj) - 1, max_views).round().astype(int)
        obj, img = [obj[i] for i in pick], [img[i] for i in pick]
    # Solve for the camera matrix and distortion (Zhang's method in OpenCV).
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    # Package the result.
    return Calibration(K, dist.ravel(), float(rms), size, len(obj))


def load_images(source: Path, step: int = 10) -> list[np.ndarray]:
    """Every ``step``-th frame of a video, or every image in a folder."""
    # Imported here to avoid a circular import.
    from findoc.io import IMAGE_EXTS, load_image, read_frames, video_info

    # A folder: load every image in it, sorted by name.
    if source.is_dir():
        return [load_image(p) for p in sorted(source.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
    # A video: number of frames...
    n = int(video_info(source)["frames"])
    # ...read every step-th one at full resolution...
    frames = read_frames(source, list(range(0, max(n, 1), step)))
    # ...in frame order.
    return [frames[k] for k in sorted(frames)]


def save_focal(focal_px: float, env: Path = Path(".env")) -> Path:
    """Write ``FINDOC_FOCAL_PX`` into a .env file (replacing an existing value)."""
    # Existing .env lines (or none).
    lines = env.read_text(encoding="utf-8").splitlines() if env.exists() else []
    # Drop any old focal length line.
    lines = [ln for ln in lines if not ln.startswith("FINDOC_FOCAL_PX=")]
    # Add the new value.
    lines.append(f"FINDOC_FOCAL_PX={focal_px:.1f}")
    # Save the file.
    env.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Path written.
    return env
