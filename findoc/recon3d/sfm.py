"""Incremental Structure-from-Motion on video keyframes.

Given a few photos of a static scene from different viewpoints, SfM recovers **where each camera
was** (rotation R, translation t) and **the 3D positions of points** seen in several photos. It
uses only image correspondences and the pinhole model (:mod:`findoc.synth.camera`):

    x ~ K (R X + t)        K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]

Steps (the classic incremental pipeline, as in COLMAP or Bundler):

1. **Features** (``extract``): SIFT keypoints and descriptors in every keyframe.
2. **Matching** (``match_pair``): nearest neighbours with Lowe's ratio test, then geometric
   verification with the **essential matrix** (5-point algorithm + RANSAC). A cheque on a desk
   is an almost *planar* scene; the 8-point fundamental-matrix method is degenerate for planes,
   while the calibrated 5-point method is not. So we assume a focal length (a typical phone:
   ``FOCAL_GUESS`` x the longer image side) and let bundle adjustment refine it.
3. **Tracks** (``build_tracks``): pairwise matches are chained with union-find into tracks, one
   per physical point (a track that hits two keypoints in the same image is inconsistent and
   dropped).
4. **Initialisation**: the pair with many matches *and* enough parallax; ``recoverPose`` gives
   the relative pose (translation known only up to scale), and the shared tracks are
   **triangulated**.
5. **Registration**: repeatedly add the image that sees the most already-reconstructed points,
   finding its pose from 2D-3D correspondences with **PnP + RANSAC**; triangulate newly
   visible tracks.
6. **Bundle adjustment** (``bundle_adjust``): jointly refine all camera poses, all 3D points and
   the shared focal length to minimise the total reprojection error (robust Huber loss, sparse
   Jacobian, SciPy ``least_squares``). Observations that still reproject badly are removed.

The result is defined only up to a similarity transform (position, orientation and **scale**
of the whole scene are arbitrary): nothing in images alone fixes the size of the world.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Records for views and the reconstruction.
from dataclasses import dataclass, field

# OpenCV: SIFT, essential matrix, PnP, homographies.
import cv2

# NumPy: linear algebra.
import numpy as np

# Non-linear least squares for bundle adjustment.
from scipy.optimize import least_squares

# Sparse Jacobian pattern (much faster).
from scipy.sparse import lil_matrix

FOCAL_GUESS = 0.8  # x longer image side: a typical phone main camera (~65-70 deg wide)
# Lowe's ratio test.
RATIO = 0.75
# RANSAC threshold for the essential matrix.
EPIPOLAR_PX = 1.5
# A view pair needs 60 verified matches.
MIN_PAIR_INLIERS = 60
MIN_ANGLE_DEG = 1.0  # minimum triangulation angle for a new point
# A 3D point must reproject within 4 pixels.
MAX_REPROJ_PX = 4.0


# One camera view.
@dataclass
class View:
    # Position in the list.
    index: int
    # Grey image.
    gray: np.ndarray
    kp: np.ndarray  # (N, 2) keypoint positions in full-resolution pixels
    # SIFT descriptors.
    des: np.ndarray
    colors: np.ndarray  # (N, 3) BGR at each keypoint
    # Camera rotation (None until registered).
    R: np.ndarray | None = None
    # Camera translation.
    t: np.ndarray | None = None

    # Registered = its pose is known.
    @property
    def registered(self) -> bool:
        return self.R is not None


# The whole reconstruction.
@dataclass
class Reconstruction:
    # Camera matrix (shared by all views: same phone).
    K: np.ndarray
    # All views.
    views: list[View]
    tracks: list[dict[int, int]]  # track -> {view index: keypoint index}
    points: dict[int, np.ndarray] = field(default_factory=dict)  # track -> 3D point
    # RMS reprojection error.
    reproj_px: float = float("nan")
    pairs: dict[tuple[int, int], int] = field(default_factory=dict)  # verified matches per pair
    focal_search: dict[float, float] = field(default_factory=dict)  # focal -> reprojection error

    # Focal length in pixels.
    @property
    def focal(self) -> float:
        return float(self.K[0, 0])

    # Views with known poses.
    def registered(self) -> list[View]:
        return [v for v in self.views if v.registered]

    def point_array(self) -> tuple[np.ndarray, np.ndarray]:
        """(track ids, (M, 3) points)."""
        # Track ids with a 3D point.
        ids = np.array(sorted(self.points), int)
        # Their positions.
        pts = np.array([self.points[i] for i in ids]) if len(ids) else np.zeros((0, 3))
        # Ids and points.
        return ids, pts

    def colors(self, ids: np.ndarray) -> np.ndarray:
        # One colour per point.
        out = []
        # Colour from the first view that sees it.
        for i in ids:
            v, k = next(iter(self.tracks[i].items()))
            out.append(self.views[v].colors[k])
        # Colours.
        return np.array(out) if out else np.zeros((0, 3))

    def project(self, view: View, X: np.ndarray) -> np.ndarray:
        # World -> camera coordinates.
        Xc = X @ view.R.T + view.t
        # Camera -> homogeneous pixels.
        x = Xc @ self.K.T
        # Divide by depth.
        return x[:, :2] / x[:, 2:3]


# ---------------------------------------------------------------------------- features, matches


def extract(images: list[np.ndarray], max_side: int = 1600, n_features: int = 4000) -> list[View]:
    # SIFT detector.
    sift = cv2.SIFT_create(nfeatures=n_features)
    # Views.
    views = []
    # For each image:
    for i, img in enumerate(images):
        # grey,
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        # shrink factor (at most 1600 px),
        s = min(1.0, max_side / max(gray.shape))
        # smaller copy,
        small = (
            gray if s == 1.0 else cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        )
        # SIFT features,
        kps, des = sift.detectAndCompute(small, None)
        # positions scaled back to full resolution,
        pts = np.array([k.pt for k in kps], np.float32).reshape(-1, 2) / s
        # no features: empty descriptors,
        if des is None:
            des = np.zeros((0, 128), np.float32)
        # pixel columns,
        xi = np.clip(pts[:, 0].round().astype(int), 0, gray.shape[1] - 1)
        # pixel rows,
        yi = np.clip(pts[:, 1].round().astype(int), 0, gray.shape[0] - 1)
        # colour at each keypoint (for the coloured point cloud),
        cols = img[yi, xi] if img.ndim == 3 else np.repeat(gray[yi, xi][:, None], 3, 1)
        # store.
        views.append(View(i, gray, pts, des, cols.astype(np.uint8)))
    # All views.
    return views


def match_pair(a: View, b: View, K: np.ndarray) -> np.ndarray:
    """Verified matches (M, 2) of keypoint indices a -> b."""
    # Too few features.
    if len(a.des) < 8 or len(b.des) < 8:
        return np.zeros((0, 2), int)
    # Two nearest matches each.
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a.des, b.des, k=2)
    # Ratio test.
    good = [m for m, *r in pairs if r and m.distance < RATIO * r[0].distance]
    # Too few.
    if len(good) < MIN_PAIR_INLIERS:
        return np.zeros((0, 2), int)
    # Index pairs.
    idx = np.array([[m.queryIdx, m.trainIdx] for m in good], int)
    # Matched positions.
    pa, pb = a.kp[idx[:, 0]], b.kp[idx[:, 1]]
    # Essential matrix with RANSAC: keeps matches consistent with a camera motion.
    try:
        E, mask = cv2.findEssentialMat(pa, pb, K, cv2.RANSAC, 0.999, EPIPOLAR_PX)
    # Solver failure.
    except cv2.error:  # degenerate sample (OpenCV's polynomial solver can fail)
        return np.zeros((0, 2), int)
    # No model.
    if E is None or mask is None:
        return np.zeros((0, 2), int)
    # Verified matches.
    return idx[mask.ravel().astype(bool)]


def build_tracks(n_views: int, matches: dict[tuple[int, int], np.ndarray]) -> list[dict[int, int]]:
    """Union-find over (view, keypoint) nodes; keep consistent tracks seen in >= 2 views."""
    # Union-find parent links over (view, keypoint) nodes.
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    # Root of x's group (with path compression).
    def find(x: tuple[int, int]) -> tuple[int, int]:
        # New node: its own root.
        parent.setdefault(x, x)
        # Walk up...
        while parent[x] != x:
            # ...shortening the path...
            parent[x] = parent[parent[x]]
            # ...to the root.
            x = parent[x]
        return x

    # Join matched keypoints into the same group.
    for (i, j), m in matches.items():
        # Each match:
        for ka, kb in m:
            # their roots,
            ra, rb = find((i, int(ka))), find((j, int(kb)))
            # merge if different.
            if ra != rb:
                parent[ra] = rb
    # Root -> members.
    groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    # Collect members.
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)
    # Tracks.
    tracks = []
    # Keep groups seen in 2+ views with at most one keypoint per view.
    for nodes in groups.values():
        # Views in the group.
        views = [v for v, _ in nodes]
        # Consistent?
        if len(nodes) >= 2 and len(set(views)) == len(views):
            # View -> keypoint.
            tracks.append({v: k for v, k in nodes})
    # Tracks.
    return tracks


# ---------------------------------------------------------------------------- geometry helpers


def triangulate(Ps: list[np.ndarray], xs: list[np.ndarray]) -> np.ndarray:
    """Linear (DLT) triangulation of one point from several views."""
    # Two equations per view.
    rows = []
    # x cross (P X) = 0 gives two linear equations.
    for P, x in zip(Ps, xs, strict=True):
        rows.append(x[0] * P[2] - P[0])
        rows.append(x[1] * P[2] - P[1])
    # Least-squares solution: last right singular vector.
    _, _, vt = np.linalg.svd(np.array(rows))
    # Homogeneous point.
    X = vt[-1]
    # Divide by w.
    return X[:3] / X[3]


def _centre(v: View) -> np.ndarray:
    # Camera centre.
    return -v.R.T @ v.t


def _angle_deg(X: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> float:
    # Rays from the point to the two cameras.
    a, b = c1 - X, c2 - X
    # Cosine of the angle between them.
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    # Angle in degrees.
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def _try_triangulate(rec: Reconstruction, tid: int) -> None:
    # Observations in registered views.
    obs = [(v, k) for v, k in rec.tracks[tid].items() if rec.views[v].registered]
    # Need two.
    if len(obs) < 2:
        return
    # Camera matrix.
    K = rec.K
    # Projection matrices.
    Ps = [K @ np.hstack([rec.views[v].R, rec.views[v].t[:, None]]) for v, _ in obs]
    # Observed positions.
    xs = [rec.views[v].kp[k] for v, k in obs]
    # Triangulate.
    X = triangulate(Ps, xs)
    # Camera centres.
    centres = [_centre(rec.views[v]) for v, _ in obs]
    # Rays nearly parallel: depth too uncertain, skip.
    if (
        max(_angle_deg(X, a, b) for i, a in enumerate(centres) for b in centres[i + 1 :])
        < MIN_ANGLE_DEG
    ):
        return
    # Check every observation:
    for (v, _k), x in zip(obs, xs, strict=True):
        # the view,
        view = rec.views[v]
        # point must be in front of the camera,
        if (view.R @ X + view.t)[2] <= 0:  # behind the camera
            return
        # and reproject close to where it was seen.
        if np.linalg.norm(rec.project(view, X[None])[0] - x) > MAX_REPROJ_PX:
            return
    # Accept.
    rec.points[tid] = X


# ---------------------------------------------------------------------------- bundle adjustment


def bundle_adjust(rec: Reconstruction, refine_focal: bool = True, iters: int = 60) -> float:
    """Refine registered poses, points and the shared focal length. Returns RMS reprojection
    error (pixels). The first registered camera is held fixed (it defines the coordinate frame)."""
    # Registered views.
    cams = rec.registered()
    # Nothing to adjust.
    if len(cams) < 2 or not rec.points:
        return float("nan")
    # View index -> camera slot.
    cam_pos = {v.index: i for i, v in enumerate(cams)}
    # Point ids.
    tids = sorted(rec.points)
    # Point id -> slot.
    pt_pos = {t: i for i, t in enumerate(tids)}
    # Observations: camera, point, pixel.
    obs_c, obs_p, obs_x = [], [], []
    # Every observation of every point in a registered view.
    for t in tids:
        for v, k in rec.tracks[t].items():
            if v in cam_pos:
                obs_c.append(cam_pos[v])
                obs_p.append(pt_pos[t])
                obs_x.append(rec.views[v].kp[k])
    # As arrays.
    obs_c, obs_p, obs_x = np.array(obs_c), np.array(obs_p), np.array(obs_x, float)
    # Counts.
    nc, npt = len(cams), len(tids)
    # Principal point.
    cx, cy = rec.K[0, 2], rec.K[1, 2]
    # Starting focal length.
    f0 = rec.K[0, 0]

    # Parameters: log focal (if refined),
    x0 = [np.log(f0)] if refine_focal else []
    # then 6 numbers per camera (rotation vector + translation; camera 0 is fixed),
    for v in cams[1:]:
        x0 += list(cv2.Rodrigues(v.R)[0].ravel()) + list(v.t)
    # then 3 per point.
    x0 = np.concatenate([np.array(x0), np.array([rec.points[t] for t in tids]).ravel()])
    # Number of focal parameters.
    nf = 1 if refine_focal else 0
    # Fixed first camera.
    r0, t0 = cams[0].R, cams[0].t

    # Parameter vector -> focal, rotations, translations, points.
    def unpack(x: np.ndarray):  # noqa: ANN202
        # Focal.
        f = np.exp(x[0]) if refine_focal else f0
        # Camera 0 is fixed.
        Rs, ts = [r0], [t0]
        # Others from the vector.
        for i in range(nc - 1):
            p = x[nf + 6 * i : nf + 6 * i + 6]
            Rs.append(cv2.Rodrigues(p[:3])[0])
            ts.append(p[3:])
        # Points.
        pts = x[nf + 6 * (nc - 1) :].reshape(npt, 3)
        # Unpacked.
        return f, np.array(Rs), np.array(ts), pts

    # Reprojection errors for all observations.
    def residuals(x: np.ndarray) -> np.ndarray:
        # Current values.
        f, Rs, ts, pts = unpack(x)
        # Each observed point in its camera's coordinates.
        Xc = np.einsum("nij,nj->ni", Rs[obs_c], pts[obs_p]) + ts[obs_c]
        # Depth (never zero).
        z = np.where(np.abs(Xc[:, 2]) < 1e-9, 1e-9, Xc[:, 2])
        # Projected pixels.
        proj = np.column_stack([f * Xc[:, 0] / z + cx, f * Xc[:, 1] / z + cy])
        # Projected minus observed.
        return (proj - obs_x).ravel()

    # Number of residuals.
    m = len(obs_c) * 2
    # Which parameters affect which residuals:
    sparsity = lil_matrix((m, len(x0)), dtype=np.uint8)
    # observation numbers.
    rows = np.arange(len(obs_c))
    # The focal affects every residual.
    if refine_focal:
        sparsity[:, 0] = 1
    # Camera parameters affect only that camera's observations.
    for s in range(6):
        sel = obs_c > 0
        cols = nf + 6 * (obs_c[sel] - 1) + s
        sparsity[2 * rows[sel], cols] = 1
        sparsity[2 * rows[sel] + 1, cols] = 1
    # Point parameters affect only that point's observations.
    for s in range(3):
        cols = nf + 6 * (nc - 1) + 3 * obs_p + s
        sparsity[2 * rows, cols] = 1
        sparsity[2 * rows + 1, cols] = 1
    # Minimise with a Huber loss (robust to outliers).
    res = least_squares(
        residuals,
        x0,
        jac_sparsity=sparsity,
        x_scale="jac",
        loss="huber",
        f_scale=1.5,
        method="trf",
        max_nfev=iters,
    )
    # Optimised values.
    f, Rs, ts, pts = unpack(res.x)
    # Store the focal length.
    rec.K[0, 0] = rec.K[1, 1] = f
    # Store the poses.
    for v, R, t in zip(cams, Rs, ts, strict=True):
        v.R, v.t = R, t
    # Store the points.
    for t, p in zip(tids, pts, strict=True):
        rec.points[t] = p
    # Final residuals.
    r = residuals(res.x).reshape(-1, 2)
    # Per-observation error.
    err = np.linalg.norm(r, axis=1)
    # drop observations that still reproject badly; drop points left with < 2 observations
    for (c, p), e in zip(zip(obs_c, obs_p, strict=True), err, strict=True):
        # Remove bad observations.
        if e > MAX_REPROJ_PX:
            rec.tracks[tids[p]].pop(cams[c].index, None)
    # Points seen in fewer than 2 views lose their 3D position.
    for t in tids:
        if sum(v in cam_pos for v in rec.tracks[t]) < 2:
            rec.points.pop(t, None)
    # RMS error of the good observations.
    rec.reproj_px = (
        float(np.sqrt(np.mean(err[err <= MAX_REPROJ_PX] ** 2)))
        if (err <= MAX_REPROJ_PX).any()
        else float("nan")
    )
    # Error.
    return rec.reproj_px


# ---------------------------------------------------------------------------- the pipeline


def _parallax_score(rec: Reconstruction, i: int, j: int, m: np.ndarray) -> float:
    """Matches x median image displacement after removing the best homography: how much true
    parallax (not just camera rotation or a plane's projective change) the pair has."""
    # Matched positions.
    pa, pb = rec.views[i].kp[m[:, 0]], rec.views[j].kp[m[:, 1]]
    # Best homography.
    H, _ = cv2.findHomography(pa, pb, cv2.RANSAC, 3.0)
    # None.
    if H is None:
        return 0.0
    # What the homography cannot explain: parallax.
    res = np.linalg.norm(
        cv2.perspectiveTransform(pa.reshape(-1, 1, 2), H).reshape(-1, 2) - pb, axis=1
    )
    # Matches times median parallax (capped).
    return float(len(m) * min(np.median(res), 20.0))


# Focal lengths to try, as fractions of the longer side.
FOCAL_SCAN = (0.6, 0.75, 0.9, 1.05, 1.2)  # x longer image side (phones: ~0.7-1.0)
FOCAL_REFINE = (0.06,)  # then try best +- these fractions of the longer side
# Try at most 2 starting poses.
MAX_INIT_CANDIDATES = 2


def _init_candidates(
    rec: Reconstruction, i: int, j: int, m: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Possible relative poses (R, t) of view j w.r.t. view i.

    The essential matrix gives one pose (``recoverPose`` picks the solution that puts most
    points in front of both cameras). But a document on a desk is a nearly **planar** scene, and
    for a plane that choice is ambiguous: two different motions explain the matches equally
    well, so the essential matrix alone can pick the wrong one (synthetic flat page: 16% error).
    We therefore also decompose the **homography** between the two views
    (``decomposeHomographyMat``: up to 4 solutions) and keep every solution that puts most
    points in front of both cameras. The caller tries each candidate and keeps the one that best
    explains *all* the views (the ambiguity exists for two views, not for many).
    """
    # Matched positions.
    pa, pb = rec.views[i].kp[m[:, 0]], rec.views[j].kp[m[:, 1]]
    # Camera matrix.
    K = rec.K
    # (R, t, score) candidates.
    cands: list[tuple[np.ndarray, np.ndarray, float]] = []
    # From the essential matrix:
    try:
        # estimate it,
        E, _ = cv2.findEssentialMat(pa, pb, K, cv2.RANSAC, 0.999, EPIPOLAR_PX)
        # decompose into the pose with most points in front.
        if E is not None and E.shape == (3, 3):
            _, R, t, _ = cv2.recoverPose(E, pa, pb, K)
            cands.append((R, t.ravel() / (np.linalg.norm(t) + 1e-12), 2.0))  # essential first
    # Solver failure.
    except cv2.error:
        pass
    # From the homography:
    H, _ = cv2.findHomography(pa, pb, cv2.RANSAC, 3.0)
    # up to 4 decompositions,
    if H is not None:
        _, Rs, ts, _ = cv2.decomposeHomographyMat(H, K)
        # first camera at the origin,
        P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
        # for each candidate:
        for R, t in zip(Rs, ts, strict=True):
            # translation length,
            nt = np.linalg.norm(t)
            # no translation: skip,
            if nt < 1e-9:
                continue
            # unit translation,
            t = t.ravel() / nt
            # second camera,
            P2 = K @ np.hstack([R, t[:, None]])
            # triangulate the matches,
            X = cv2.triangulatePoints(P1, P2, pa.T.astype(np.float64), pb.T.astype(np.float64))
            # to 3D,
            X = (X[:3] / X[3]).T
            # points in front of both cameras,
            front = (X[:, 2] > 0) & ((X @ R.T + t)[:, 2] > 0)
            # keep if most are.
            if front.mean() > 0.8:
                cands.append((R, t, float(front.mean())))
    # drop near-duplicates (the essential solution often equals one homography solution)
    # Remove near-duplicates, best first.
    unique: list[tuple[np.ndarray, np.ndarray]] = []
    for R, t, _ in sorted(cands, key=lambda c: -c[2]):
        if all(np.linalg.norm(R - R2) > 1e-3 or np.linalg.norm(t - t2) > 1e-3 for R2, t2 in unique):
            unique.append((R, t))
    # At most 2 candidates.
    return unique[:MAX_INIT_CANDIDATES]


def _grazing(rec: Reconstruction, max_deg: float = 70.0) -> bool:
    """True if the cameras look along the scene's dominant plane instead of at it.

    A document capture always looks down at a page. A wrong initial pose for a near-planar scene
    can still fit the images (low reprojection error) by collapsing the points into a plane that
    contains the cameras; this rejects such reconstructions.
    """
    # 3D points.
    _, pts = rec.point_array()
    # Too few: reject.
    if len(pts) < 10:
        return True
    # Centre.
    c = pts.mean(axis=0)
    # Dominant plane normal.
    normal = np.linalg.svd(pts - c, full_matrices=False)[2][2]
    # Angle of each camera from the normal.
    angles = []
    # For each camera:
    for v in rec.registered():
        # direction from the centre to the camera,
        d = -v.R.T @ v.t - c
        # its angle to the normal.
        angles.append(
            np.degrees(np.arccos(min(1.0, abs(d @ normal) / (np.linalg.norm(d) + 1e-12))))
        )
    # Median angle too large: cameras lie in the plane (collapsed).
    return float(np.median(angles)) > max_deg


def _incremental(
    views: list[View], matches: dict[tuple[int, int], np.ndarray], K: np.ndarray, min_views: int
) -> Reconstruction | None:
    """Incremental SfM with a fixed focal length (the search over focal lengths calls this).
    Tries every initial-pose candidate and keeps the reconstruction that registers the most
    views with the lowest reprojection error."""
    # Tracks for choosing the start pair.
    probe = Reconstruction(K.copy(), views, build_tracks(len(views), matches))
    # Start from the pair with the most parallax.
    i, j = max(matches, key=lambda p: _parallax_score(probe, p[0], p[1], matches[p]))
    # Best reconstruction.
    best: Reconstruction | None = None
    # Its poses.
    best_poses: list[tuple[np.ndarray | None, np.ndarray | None]] = []
    # Try each starting pose:
    for R, t in _init_candidates(probe, i, j, matches[(i, j)]):
        # build the reconstruction,
        rec = _grow(views, matches, K, i, j, R, t, min_views)
        # skip failures and collapsed ones,
        if rec is None or _grazing(rec):
            continue
        # prefer more views, then lower error,
        key = (len(rec.registered()), -rec.reproj_px)
        # keep the best,
        if best is None or key > (len(best.registered()), -best.reproj_px):
            # and remember its poses.
            best = rec
            best_poses = [(v.R, v.t) for v in views]
    if best is not None:  # candidates share the View objects: restore the winner's poses
        # Restore them.
        for v, (R, t) in zip(views, best_poses, strict=True):
            v.R, v.t = R, t
    # Best.
    return best


def _grow(
    views: list[View],
    matches: dict[tuple[int, int], np.ndarray],
    K: np.ndarray,
    i: int,
    j: int,
    R: np.ndarray,
    t: np.ndarray,
    min_views: int,
) -> Reconstruction | None:
    """Triangulate the initial pair, register the other views by PnP, bundle-adjust."""
    # Reset all poses.
    for v in views:
        v.R, v.t = None, None
    # New reconstruction.
    rec = Reconstruction(K.copy(), views, build_tracks(len(views), matches))
    # Matches per pair.
    rec.pairs = {k: len(v) for k, v in matches.items()}
    # First camera at the origin.
    views[i].R, views[i].t = np.eye(3), np.zeros(3)
    # Second camera at the candidate pose.
    views[j].R, views[j].t = R, np.asarray(t, float).ravel()
    # Triangulate what the pair sees.
    for tid in range(len(rec.tracks)):
        _try_triangulate(rec, tid)
    # Too few points.
    if len(rec.points) < 20:
        return None
    # Refine the first two cameras and their points.
    bundle_adjust(rec, refine_focal=False)

    # --- register the remaining views by PnP
    # Add views one at a time:
    while True:
        # the unregistered view seeing the most 3D points,
        best, best_corr = None, []
        # (look at each)
        for v in views:
            # (skip registered ones)
            if v.registered:
                continue
            # its 3D-2D correspondences,
            corr = [
                (rec.points[t], v.kp[tr[v.index]])
                for t, tr in enumerate(rec.tracks)
                if t in rec.points and v.index in tr
            ]
            # keep the one with the most.
            if len(corr) > len(best_corr):
                best, best_corr = v, corr
        # None with enough: stop.
        if best is None or len(best_corr) < 12:
            break
        # 3D points...
        obj = np.array([c[0] for c in best_corr], np.float64)
        # ...and their pixels.
        img = np.array([c[1] for c in best_corr], np.float64)
        # PnP with RANSAC: the camera pose from 3D-2D correspondences.
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, img, rec.K, None, iterationsCount=500, reprojectionError=MAX_REPROJ_PX
        )
        # Failed: stop.
        if not ok or inl is None or len(inl) < 12:
            break
        # Inliers.
        inl = inl.ravel()
        # Refine the pose on the inliers.
        cv2.solvePnPRefineLM(obj[inl], img[inl], rec.K, None, rvec, tvec)
        # Store it.
        best.R, best.t = cv2.Rodrigues(rvec)[0], tvec.ravel()
        # Triangulate new points this view makes possible.
        for tid, tr in enumerate(rec.tracks):
            if tid not in rec.points and best.index in tr:
                _try_triangulate(rec, tid)
        # Bundle-adjust every 3 views.
        if len(rec.registered()) % 3 == 0:
            bundle_adjust(rec, refine_focal=False)
    # Too few views registered.
    if len(rec.registered()) < min_views:
        return None
    # Triangulate late points.
    for tid in range(len(rec.tracks)):  # points that became triangulable late
        if tid not in rec.points:
            _try_triangulate(rec, tid)
    # Final adjustment.
    bundle_adjust(rec, refine_focal=False, iters=100)
    # Reconstruction.
    return rec


def reconstruct(
    images: list[np.ndarray],
    focal_guess: float | None = None,
    min_views: int = 3,
    views: list[View] | None = None,
) -> Reconstruction | None:
    """Run incremental SfM on ``images`` (BGR, same size). None if it cannot initialise.

    **Focal length search.** A phone video has no reliable calibration, and a cheque on a desk is
    a nearly planar scene, where bundle adjustment started from a wrong focal length settles in a
    local minimum: the reconstruction bows into a dome and the reprojection error stays high
    (synthetic flat page: guess -> f = 1025 px, error 0.56 px, planarity 1.6%; true f = 1065 px,
    error 0.33 px, planarity 0.24%). The error is clearly lowest near the true focal length, so we
    scan focal lengths from 0.6 to 1.2 x the longer image side in 15% steps (each run with a
    fixed focal length and the same RANSAC seed, so runs are comparable), refine around the best
    with +-6% steps, keep the lowest error, and only then let bundle adjustment
    refine the focal length. Features and matches are computed once and reused. Synthetic fold:
    error 0.51 px at 1088 px (true 1065) against ~1 px elsewhere.
    """
    # Image size.
    h, w = images[0].shape[:2]
    # Longer side.
    long = max(w, h)
    # Initial focal guess.
    f0 = focal_guess or FOCAL_GUESS * long
    # Initial camera matrix.
    K0 = np.array([[f0, 0, w / 2], [0, f0, h / 2], [0, 0, 1]], float)
    # Features (reuse if given).
    views = views if views is not None else extract(images)
    # Verified matches per view pair.
    matches = {}
    # Match every pair.
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            # Verify.
            m = match_pair(views[i], views[j], K0)
            # Keep good pairs.
            if len(m) >= MIN_PAIR_INLIERS:
                matches[(i, j)] = m
    # Nothing matched.
    if not matches:
        return None
    # Focal -> error.
    search: dict[float, float] = {}

    # One reconstruction at a fixed focal length.
    def run(f: float) -> Reconstruction | None:
        cv2.setRNGSeed(0)  # deterministic RANSAC: runs at different focal lengths are comparable
        # Camera matrix.
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)
        # Reconstruct.
        rec = _incremental(views, matches, K, min_views)
        # Record the error.
        search[round(f, 1)] = round(rec.reproj_px, 4) if rec is not None else float("inf")
        # Result.
        return rec

    # Calibrated: use it.
    if focal_guess:
        best_f = focal_guess
        best = run(best_f)
    # Otherwise search:
    else:
        # best so far,
        best, best_f = None, None
        # coarse scan,
        for c in FOCAL_SCAN:
            # try,
            rec = run(c * long)
            # keep the lowest error,
            if rec is not None and (best is None or rec.reproj_px < best.reproj_px):
                best, best_f = rec, c * long
        # then refine around the best.
        for step in FOCAL_REFINE:
            # Nothing worked.
            if best_f is None:
                break
            # Try a bit lower and higher.
            for f in (best_f - step * long, best_f + step * long):
                # Try.
                rec = run(f)
                # Keep if better.
                if rec is not None and rec.reproj_px < best.reproj_px:
                    best, best_f = rec, f
    # No reconstruction.
    if best is None:
        return None
    # runs share the View objects (later runs overwrite poses), so redo the best one, same seed
    # Keep the search record.
    scan = dict(search)
    # Redo the best run.
    rec = run(best_f)
    # Restore the record.
    search.clear()
    search.update(scan)
    # Failed on redo.
    if rec is None:
        return None
    # Refine the focal only if not calibrated.
    refine = focal_guess is None  # a calibrated focal length is kept fixed
    # Final bundle adjustment...
    bundle_adjust(rec, refine_focal=refine, iters=100)
    # ...twice (after removing outliers).
    bundle_adjust(rec, refine_focal=refine, iters=50)
    # Keep the search record.
    rec.focal_search = search
    # Reconstruction.
    return rec
