"""Document tracking through a video with KLT optical flow (FR-TRK-01/04).

**Optical flow** estimates how each pixel moves between two frames. The **Lucas-Kanade**
method assumes brightness constancy and small motion, so around a point the image changes
linearly with displacement d = (u, v):

    I_x u + I_y v + I_t = 0      (one equation per pixel)

Over a small window (21 x 21 px) that gives an over-determined linear system solved by least
squares; it is well conditioned only where the window has gradients in two directions, i.e. at
**corners**, which is why we track **Shi-Tomasi corners** (points whose structure tensor has
two large eigenvalues). The **pyramidal** version solves coarse-to-fine on downscaled copies,
so motions larger than the window are still recovered.

Robustness measures:

* **Forward-backward check**: track each point forward (t-1 to t) and back again (t to t-1); if
  it doesn't return within 1 px, the track is unreliable (occlusion, blur, drift) and dropped.
* **Reference-anchored homography**: every surviving point also remembers where it was in the
  *reference* frame (where it was detected). The document is flat, so reference and current
  positions are related by one homography, estimated with RANSAC; the document's corners in the
  reference frame are mapped through it. Drift therefore doesn't accumulate frame by frame,
  only at re-detections.
* **Re-detection with drift correction**: when fewer than ``MIN_TRACKS`` points survive, new
  corners are detected inside the current document outline and that frame becomes the new
  reference. Each such reset would freeze in whatever small error the estimate has (drift), so
  at that moment the Phase 1 page detector is also run: if it finds a quad clear of the image
  border that agrees with the track (within ``SNAP_MAX`` of the diagonal), the reference snaps
  to the detector's corners; if the detector can't confirm (page edge hidden or out of view),
  the track is checked against the stored anchor appearance instead (see below). Tracking gives
  continuity, detection and matching give accuracy.
* **Start**: tracking starts at the first frame where the page detector finds the whole
  document, with an outline clear of the image border. A clipped outline would make the
  tracker follow only part of the page.
* **Loss and re-localisation**: if too few points survive to fit a homography, the document is
  lost for that frame. Each later frame is matched against an **anchor** (the first frame where
  the document was found, with SIFT features inside the document) using the Phase 2 recipe:
  ratio test + RANSAC homography. Matching against stored appearance relocates the whole
  document even when only part of it is back in view. The Phase 1 page detector is the last
  resort, and only trusted when the quad it finds is clear of the image border (a document
  cut off by the border would give a wrong, smaller quad).
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Records for per-frame and overall results.
from dataclasses import dataclass, field

# OpenCV: optical flow, features, homographies.
import cv2

# NumPy: point arrays.
import numpy as np

# Page detector (to start and to recover tracking).
from findoc.preprocess.detect import find_document

# Laplacian sharpness.
from findoc.preprocess.quality import sharpness

# Lucas-Kanade settings: 21x21 window, 3 pyramid levels, up to 30 iterations.
LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)
# Up to 600 good corners at least 7 pixels apart.
FEATURE_PARAMS = dict(maxCorners=600, qualityLevel=0.01, minDistance=7, blockSize=7)
FB_MAX_ERROR = 1.0  # px, forward-backward consistency
# Inlier distance for the homography.
RANSAC_PX = 3.0
# Fewer surviving points than this: refresh the point set.
MIN_TRACKS = 150
# Need at least 20 points to fit a homography.
MIN_FOR_HOMOGRAPHY = 20
# Matches needed to re-find a lost page.
RELOC_MIN_INLIERS = 25
# Lowe's ratio test.
RATIO = 0.75
# Minimum margin from the image border...
BORDER_PX = 4
# ...or 1% of the longer side.
BORDER_FRACTION = 0.01
SHARPNESS_SIGMA = 1.0  # pre-smoothing before the Laplacian (noise suppression)
SNAP_MAX = 0.01  # max disagreement (fraction of the frame diagonal) to accept a detector snap


# Tracking result for one frame.
@dataclass
class FrameTrack:
    # Frame position in the list.
    index: int
    corners: np.ndarray | None  # (4, 2) document corners in this frame, None if lost
    n_tracks: int  # surviving tracked points
    motion_px: float  # median point displacement from the previous frame
    sharpness: float  # Laplacian variance inside the document region
    coverage: float  # document area / frame area
    in_frame: bool  # all four corners inside the image
    # The point set was refreshed here.
    redetected: bool = False
    # The page was found again after being lost.
    reacquired: bool = False
    # Corners were corrected using the detector.
    snapped: bool = False


# Result for the whole video.
@dataclass
class TrackResult:
    # One FrameTrack per frame.
    frames: list[FrameTrack] = field(default_factory=list)
    # Counters.
    redetections: int = 0
    reacquisitions: int = 0
    snaps: int = 0
    # Why tracking never started, if it didn't: "partial" = the page detector only ever found
    # outlines cut off by the image border; "not_found" = it found no page at all.
    start_problem: str | None = None

    # Frames where the page was lost.
    @property
    def lost(self) -> int:
        return sum(f.corners is None for f in self.frames)


def quad_mask(shape: tuple[int, int], corners: np.ndarray, shrink: float = 0.03) -> np.ndarray:
    """Binary mask of the document quadrilateral, shrunk slightly away from its border."""
    # Quad centre.
    centre = corners.mean(axis=0)
    # Shrink towards the centre.
    inner = centre + (corners - centre) * (1 - shrink)
    # Empty mask...
    mask = np.zeros(shape, np.uint8)
    # ...filled inside.
    cv2.fillConvexPoly(mask, inner.astype(np.int32), 255)
    # Mask.
    return mask


def region_sharpness(gray: np.ndarray, corners: np.ndarray | None, width: int = 600) -> float:
    """Sharpness (Laplacian variance) of the document, measured on the **rectified** document.

    Warping the quad to a rectangle (at most ``width`` px wide, never upsampled) means every
    frame shows the same content at nearly the same scale, so the score changes with blur, not
    with viewpoint or how much textured desk is in view.
    """
    # No page: sharpness of the whole (shrunk) frame.
    if corners is None:
        h, w = gray.shape[:2]
        s = width / max(h, w)
        return sharpness(
            cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        )
    # Corners.
    tl, tr, br, bl = corners.astype(np.float32)
    # Average width of the page in the image.
    top_bottom = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    # Width / height.
    aspect = top_bottom / max((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2, 1e-6)
    width = int(min(width, max(64, top_bottom)))  # never upsample: that would hide blur
    # Matching height.
    height = max(8, round(width / max(aspect, 1e-3)))
    # Target rectangle.
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    # Rectify the page.
    flat = cv2.warpPerspective(
        gray, cv2.getPerspectiveTransform(corners.astype(np.float32), dst), (width, height)
    )
    m = int(0.03 * width)  # skip a thin border so the page edge / desk don't count
    # Light smoothing first: Laplacian variance also rises with pixel noise, which would make a
    # noisy blurred frame look sharp. sigma = 1 px removes noise but keeps real edges (rank
    # correlation with true blur on a small 640x360 clip: -0.15 without, -0.82 with).
    return sharpness(cv2.GaussianBlur(flat[m:-m, m:-m], (0, 0), SHARPNESS_SIGMA))


def _coverage_and_inside(corners: np.ndarray, shape: tuple[int, int]) -> tuple[float, bool]:
    """Coverage, and whether the whole document is in view. A corner on (or within a few pixels
    of) the image border counts as *not* in view: the page detector clips outlines that run off
    the image to the border, so a corner there usually means the page continues beyond it."""
    # Frame size.
    h, w = shape
    # Page area.
    area = cv2.contourArea(corners.astype(np.float32))
    # Coverage and whether fully in view.
    return float(area / (w * h)), _clear_of_border(corners, shape)


def detect_features(gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
    # Shi-Tomasi corners inside the page only.
    pts = cv2.goodFeaturesToTrack(gray, mask=quad_mask(gray.shape, corners), **FEATURE_PARAMS)
    # (N, 1, 2) float32, or empty.
    return np.empty((0, 1, 2), np.float32) if pts is None else pts.astype(np.float32)


class Anchor:
    """Stored appearance of the document for re-localisation after the track is lost."""

    # Remember SIFT features of the page from a good frame.
    def __init__(self, gray: np.ndarray, corners: np.ndarray) -> None:
        # SIFT detector.
        self.sift = cv2.SIFT_create(nfeatures=1500)
        # Page corners in that frame.
        self.corners = corners.astype(np.float32)
        # Features inside the page.
        self.kp, self.des = self.sift.detectAndCompute(gray, quad_mask(gray.shape, corners, 0.0))

    def locate(self, gray: np.ndarray) -> np.ndarray | None:
        # Too few stored features.
        if self.des is None or len(self.kp) < RELOC_MIN_INLIERS:
            return None
        # Features in the new frame.
        kp, des = self.sift.detectAndCompute(gray, None)
        # Too few.
        if des is None or len(kp) < RELOC_MIN_INLIERS:
            return None
        # Two nearest matches each.
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(self.des, des, k=2)
        # Ratio test.
        good = [m for m, *rest in pairs if rest and m.distance < RATIO * rest[0].distance]
        # Not enough.
        if len(good) < RELOC_MIN_INLIERS:
            return None
        # Stored positions...
        src = np.float32([self.kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        # ...and new positions.
        dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        # Homography with RANSAC.
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX)  # noqa: N806
        # Not reliable.
        if H is None or int(inl.sum()) < RELOC_MIN_INLIERS:
            return None
        # Map the stored corners into the new frame.
        corners = cv2.perspectiveTransform(self.corners.reshape(-1, 1, 2), H).reshape(4, 2)
        # Accept only a convex result.
        return corners if cv2.isContourConvex(corners.astype(np.float32)) else None


def _clear_of_border(corners: np.ndarray, shape: tuple[int, int]) -> bool:
    """All corners at least a margin inside the image: 1% of the longer side, at least
    ``BORDER_PX``. The margin scales with the image because the learned detector (Phase 4)
    predicts at 256 px, so its outline of a page running off the frame can stop a mask cell or
    two (about 1% of the image) short of the border."""
    # Frame size.
    h, w = shape
    # Margin.
    m = max(BORDER_PX, BORDER_FRACTION * max(h, w))
    # Every corner inside the margin.
    return bool(np.all((corners > m) & (corners < [w - 1 - m, h - 1 - m])))


def snap_to_detection(frame: np.ndarray, corners: np.ndarray) -> np.ndarray | None:
    """Detector corners if they agree with ``corners`` and the page is clear of the border."""
    # Run the detector.
    det = find_document(frame)
    # Nothing useful, or touching the border.
    if det.method == "full_frame" or not _clear_of_border(det.corners, frame.shape[:2]):
        return None
    # Frame diagonal.
    diag = float(np.hypot(*frame.shape[:2]))
    # Too different from the tracked corners: do not trust.
    if np.linalg.norm(det.corners - corners, axis=1).mean() > SNAP_MAX * diag:
        return None
    # Agreeing detector corners.
    return det.corners.astype(np.float32)


def _initial_corners(frames: list[np.ndarray]) -> tuple[int | None, np.ndarray | None, str | None]:
    """First frame where the page detector finds the **whole** document.

    An outline touching the image border is rejected: the detector clips a page that runs off
    the image to the border, so tracking it would follow only part of the document (found with a
    real portrait video of a cheque wider than the frame). Returns (index, corners, problem).
    """
    # Did we see a page cut off by the border?
    partial = False
    # Search frames in order.
    for i, frame in enumerate(frames):
        # Detect.
        det = find_document(frame)
        # Nothing found.
        if det.method == "full_frame":
            continue
        # Whole page in view: start here.
        if _clear_of_border(det.corners, frame.shape[:2]):
            return i, det.corners, None
        # Seen, but cut off.
        partial = True
    # Never fully in view; say why.
    return None, None, "partial" if partial else "not_found"


def track_document(
    frames: list[np.ndarray], start_corners: np.ndarray | None = None
) -> TrackResult:
    """Track the document through ``frames`` (BGR). Returns per-frame corners and metrics."""
    # Grey frames.
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    # Find the starting frame and corners...
    if start_corners is None:
        start, ref_corners, problem = _initial_corners(frames)
    # ...or use the given ones.
    else:
        start, ref_corners, problem = 0, start_corners.astype(np.float32), None
    # Result.
    result = TrackResult()
    # Frame size.
    shape = grays[0].shape
    if start is None or ref_corners is None:  # the whole document is never in view
        # Record why.
        result.start_problem = problem
        # Every frame lost.
        result.frames = [
            FrameTrack(i, None, 0, 0.0, region_sharpness(g, None), 0.0, False)
            for i, g in enumerate(grays)
        ]
        return result

    # Frames before the document was first found are recorded as lost.
    # Frames before the start are lost.
    for i in range(start):
        result.frames.append(
            FrameTrack(i, None, 0, 0.0, region_sharpness(grays[i], None), 0.0, False)
        )

    # Remember the page's appearance for recovery.
    anchor = Anchor(grays[start], ref_corners)
    # Points in the reference frame.
    p_ref = detect_features(grays[start], ref_corners)
    # Points in the previous frame (initially the same).
    p_prev = p_ref.copy()
    # Coverage of the start frame.
    cov, inside = _coverage_and_inside(ref_corners, shape)
    # Record the start frame.
    result.frames.append(
        FrameTrack(
            start,
            ref_corners.copy(),
            len(p_ref),
            0.0,
            region_sharpness(grays[start], ref_corners),
            cov,
            inside,
        )
    )
    # Current corners.
    corners = ref_corners

    # For every later frame:
    for t in range(start + 1, len(frames)):
        # previous and current grey frames,
        prev, cur = grays[t - 1], grays[t]
        # surviving points and median motion.
        n_good, motion = 0, 0.0
        # Enough points to track:
        if len(p_prev) >= MIN_FOR_HOMOGRAPHY:
            # track forward with pyramidal Lucas-Kanade,
            p_cur, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p_prev, None, **LK_PARAMS)
            # then track the result backward,
            p_back, st_back, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p_cur, None, **LK_PARAMS)
            # and measure how far each point lands from where it started.
            fb_err = np.linalg.norm((p_back - p_prev).reshape(-1, 2), axis=1)
            # Keep points tracked both ways with < 1 pixel error.
            good = (st.ravel() == 1) & (st_back.ravel() == 1) & (fb_err < FB_MAX_ERROR)
            # Keep only good points (in reference, previous and current).
            p_ref, p_prev_g, p_cur = p_ref[good], p_prev[good], p_cur[good]
            # How many.
            n_good = int(good.sum())
            # Median motion between frames.
            if n_good:
                motion = float(np.median(np.linalg.norm((p_cur - p_prev_g).reshape(-1, 2), axis=1)))
        # Too few points: nothing tracked.
        else:
            p_cur = np.empty((0, 1, 2), np.float32)

        # Corners in this frame.
        new_corners = None
        # Enough points:
        if n_good >= MIN_FOR_HOMOGRAPHY:
            # homography from the reference frame to this one,
            H, inl = cv2.findHomography(p_ref, p_cur, cv2.RANSAC, RANSAC_PX)  # noqa: N806
            # if found:
            if H is not None:
                # keep inliers only,
                keep = inl.ravel().astype(bool)
                # (both lists)
                p_ref, p_cur = p_ref[keep], p_cur[keep]
                # count them,
                n_good = int(keep.sum())
                # and map the reference corners into this frame.
                new_corners = cv2.perspectiveTransform(ref_corners.reshape(-1, 1, 2), H).reshape(
                    4, 2
                )
                # A twisted quad means a bad fit.
                if not cv2.isContourConvex(new_corners.astype(np.float32)):
                    new_corners = None

        # Start this frame's record.
        frame = FrameTrack(t, None, n_good, motion, 0.0, 0.0, False)
        if new_corners is None:  # lost: re-localise from the anchor, else the page detector
            # Lost: try the stored appearance...
            new_corners = anchor.locate(cur)
            # ...then the page detector.
            if new_corners is None:
                # Detect.
                det = find_document(frames[t])
                # Accept a whole page.
                if det.method != "full_frame" and _clear_of_border(det.corners, shape):
                    new_corners = det.corners
            # Recovered.
            if new_corners is not None:
                frame.reacquired = True
                result.reacquisitions += 1
        # Page located in this frame:
        if new_corners is not None:
            # update the corners,
            corners = new_corners
            # record them,
            frame.corners = corners.copy()
            # and coverage.
            frame.coverage, frame.in_frame = _coverage_and_inside(corners, shape)
            # Too few points left (or just recovered): start a fresh point set.
            if n_good < MIN_TRACKS or frame.reacquired:  # refresh the point set
                # Correct drift before freezing a new reference: prefer the page detector
                # when it agrees, otherwise re-localise against the anchor's appearance.
                # Try the detector first.
                snapped = snap_to_detection(frames[t], corners)
                # Else the anchor.
                if snapped is None and not frame.reacquired:
                    snapped = anchor.locate(cur)
                # Corrected:
                if snapped is not None:
                    # use the corrected corners.
                    corners = snapped
                    frame.corners = corners.copy()
                    frame.coverage, frame.in_frame = _coverage_and_inside(corners, shape)
                    frame.snapped = True
                    result.snaps += 1
                # This frame becomes the new reference.
                ref_corners = corners.astype(np.float32)
                # New points.
                p_ref = detect_features(cur, ref_corners)
                # Current = reference.
                p_cur = p_ref.copy()
                # Note the refresh.
                frame.redetected = not frame.reacquired
                result.redetections += int(frame.redetected)
        # Sharpness of the page in this frame.
        frame.sharpness = region_sharpness(cur, frame.corners)
        # Store the frame.
        result.frames.append(frame)
        # Current points become previous.
        p_prev = p_cur
    # All frames.
    return result


def draw_track(
    frame: np.ndarray, track: FrameTrack, colour: tuple[int, int, int] = (0, 220, 0)
) -> np.ndarray:
    """Overlay the tracked document outline and frame metrics."""
    # Copy.
    out = frame.copy()
    # Draw the outline.
    if track.corners is not None:
        cv2.polylines(out, [track.corners.astype(np.int32).reshape(-1, 1, 2)], True, colour, 3)
    # Frame info.
    label = f"#{track.index} sharp {track.sharpness:.0f} tracks {track.n_tracks}"
    # Mark lost frames.
    if track.corners is None:
        label += " LOST"
    # Outlined white text.
    cv2.putText(out, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(out, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    # Annotated frame.
    return out
