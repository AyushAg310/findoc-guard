"""From a sparse 3D reconstruction to a flat document image.

1. **Document points**: SfM reconstructs the desk too. We keep the 3D points whose projection in
   the reference view falls inside the document outline (tracked corners or a segmentation
   mask).
2. **Surface fit** (``fit_surface``): a plane through the document points (PCA) gives a local
   frame (a, b along the page, height h above it). Height is modelled as a smooth function
   h(a, b), a **thin-plate spline** with smoothing: the surface with the least bending energy
   that passes close to the points. Refitted three times, each time dropping points more than 3
   robust standard deviations off the previous fit (mismatched features, desk points that
   project inside the outline).
   ``planarity`` = RMS height / page diagonal: below ``PLANAR_RMS`` the page is flat and the 2D
   homography of Phase 1 is already exact.
3. **Mesh by ray casting** (``grid_in_quad`` + ``cast_rays``): a grid of pixels over the
   document in the reference image; each pixel's viewing ray is intersected with the fitted
   surface, giving one 3D vertex per pixel, so every vertex has a known image position.
4. **ARAP flattening** (``arap_flatten``): find 2D positions (u, v) for the vertices so every
   triangle keeps its 3D shape as well as possible: "as rigid as possible" (Liu et al., 2008).
   Alternate a *local* step (for each triangle, the best rotation R_t between its flat isometric
   shape and its current 2D shape, by SVD) and a *global* step (solve one sparse linear system,
   the cotangent Laplacian, for all vertices given the rotations), until the vertices stop
   moving. Paper is developable, so the result is nearly distortion-free; ``stretch`` reports
   how close.
5. **Unwarp** (``unwarp``): rasterise the flat mesh at output resolution; for every output pixel,
   barycentric interpolation of its triangle's *image* positions gives where to sample the
   photo; one ``cv2.remap`` builds the flat page. The same two arrays (``map_x``, ``map_y``) are
   the **correspondence map** flat page -> original photo, which Phase 6 uses to show tamper
   evidence on the original photo.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Surface fit record.
from dataclasses import dataclass

# OpenCV: rasterising and remapping.
import cv2

# NumPy: geometry.
import numpy as np

# Sparse matrices for the ARAP system.
import scipy.sparse as sp

# Thin-plate spline fitting.
from scipy.interpolate import RBFInterpolator

# Factorise the sparse system once, solve many times.
from scipy.sparse.linalg import factorized

# Below 0.3% of the diagonal the page counts as flat.
PLANAR_RMS = 0.003  # RMS height / page diagonal below which the page counts as flat
# Need 60 desk points to model the desk.
MIN_DESK_POINTS = 60


class _HeightField:
    """Robust thin-plate-spline height field h(a, b) on normalised coordinates."""

    # Fit, drop outliers, refit (3 rounds), then a final fit.
    def __init__(self, ab: np.ndarray, h: np.ndarray, scale: float, smoothing: float) -> None:
        # Normalising scale (page diagonal).
        self.scale = scale
        # Points used in the fit.
        keep = np.ones(len(h), bool)
        # Robust fitting:
        for _ in range(3):
            # fit to the kept points,
            self._fit(ab[keep], h[keep], smoothing)
            # residuals of all points,
            res = h - self(ab)
            # robust spread,
            mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-12
            # keep points within 3 spreads.
            keep = np.abs(res) < max(3 * mad, 1e-4 * scale)
        self._fit(ab[keep], h[keep], smoothing)
        # Remember which points were kept (after the final fit above).
        self.keep = keep

    def _fit(self, ab: np.ndarray, h: np.ndarray, smoothing: float) -> None:
        # Smooth thin-plate spline through the points (smoothing grows with the point count).
        self.rbf = RBFInterpolator(
            ab / self.scale,
            h / self.scale,
            kernel="thin_plate_spline",
            smoothing=smoothing * len(h),
        )

    def __call__(self, ab: np.ndarray) -> np.ndarray:
        # Height at (a, b), back in original units.
        return self.rbf(ab / self.scale) * self.scale


# A fitted page surface.
@dataclass
class SurfaceFit:
    origin: np.ndarray  # plane origin (3,)
    axes: np.ndarray  # (3, 3) rows: a, b, normal
    doc: _HeightField  # document height above the plane
    ground: _HeightField | None  # desk height above the plane (reconstruction "doming")
    planarity: float  # RMS height of the page *above the desk* / page diagonal
    # Points used.
    n_points: int
    # Points kept after outlier removal.
    n_inliers: int
    # Desk points kept.
    n_desk: int

    def to_local(self, X: np.ndarray) -> np.ndarray:
        # World -> local (a, b, height) coordinates.
        return (X - self.origin) @ self.axes.T

    def height(self, ab: np.ndarray) -> np.ndarray:
        """Height of the reconstructed page above the plane (includes any doming)."""
        return self.doc(ab)

    def relief(self, ab: np.ndarray) -> np.ndarray:
        """Height of the page above the *desk*: the real bend, with doming removed."""
        return self.doc(ab) - (self.ground(ab) if self.ground is not None else 0.0)


def fit_surface(
    points: np.ndarray, desk: np.ndarray | None = None, smoothing: float = 1e-3
) -> SurfaceFit:
    """Robust smooth height field over (N, 3) document points.

    ``desk``: 3D points on the desk around the page. SfM of a nearly planar scene with an
    uncertain focal length bows the whole reconstruction into a dome; the desk is known to be
    flat, so a smooth fit to the desk points measures that distortion, and the page's real bend
    is its height *relative to the desk* (``relief``).
    """
    # Centre of the page points.
    origin = points.mean(axis=0)
    # Principal axes: two along the page, one normal.
    _, _, vt = np.linalg.svd(points - origin, full_matrices=False)
    # Use them as the local frame.
    axes = vt.copy()
    # Points in that frame.
    local = (points - origin) @ axes.T
    # Position on the plane and height above it.
    ab, h = local[:, :2], local[:, 2]
    # Page diagonal (for scaling).
    diag = float(np.linalg.norm(ab.max(0) - ab.min(0)))
    # Fit the page height field.
    doc = _HeightField(ab, h, diag, smoothing)
    # Desk height field (optional).
    ground = None
    # Desk points used.
    n_desk = 0
    # Enough desk points:
    if desk is not None and len(desk) >= MIN_DESK_POINTS:
        # desk points in the same frame,
        dl = (desk - origin) @ axes.T
        # fit a smoother height field to them,
        ground = _HeightField(dl[:, :2], dl[:, 2], diag, smoothing * 10)  # smoother: a trend
        # count kept desk points.
        n_desk = int(ground.keep.sum())
    # Assemble.
    fit = SurfaceFit(origin, axes, doc, ground, 0.0, len(h), int(doc.keep.sum()), n_desk)
    # Page height above the desk at the kept points.
    rel = fit.relief(ab[doc.keep])
    # No desk: measure around the median height.
    if ground is None:
        rel = rel - np.median(rel)
    # RMS height / diagonal: how bent the page is.
    fit.planarity = float(np.sqrt(np.mean(rel**2)) / diag)
    # Surface fit.
    return fit


def cast_rays(
    fit: SurfaceFit, K: np.ndarray, R: np.ndarray, t: np.ndarray, pix: np.ndarray, iters: int = 30
) -> np.ndarray:
    """Intersect the viewing rays of image pixels (N, 2) with the fitted surface -> (N, 3).

    Along each ray X(lam) = C + lam d, find where g(lam) = height_above_plane(X) - h(a, b) = 0.
    The crossing is bracketed by sampling lam around the ray's intersection with the plane, then
    refined by bisection, which always converges. (A simple fixed-point iteration diverges where
    the surface is steep relative to the ray.) Rays with no crossing get NaN.
    """
    # Camera centre in world coordinates.
    centre = -R.T @ t
    # Viewing ray direction for each pixel (inverse camera matrix, then rotate to world).
    rays = np.column_stack([pix, np.ones(len(pix))]) @ np.linalg.inv(K).T @ R  # world directions
    # Camera centre in the surface frame.
    c_loc = fit.to_local(centre[None])[0]
    # Ray directions in the surface frame.
    d_loc = rays @ fit.axes.T

    # Signed distance above the surface at distance lam along each ray.
    def g(lam: np.ndarray) -> np.ndarray:
        # Points along the rays.
        p = c_loc + lam[:, None] * d_loc
        # Height above the plane minus surface height.
        return p[:, 2] - fit.height(p[:, :2])

    lam0 = -c_loc[2] / d_loc[:, 2]  # on the plane h = 0
    # Search 50%-150% of that distance, 41 samples.
    fracs = np.linspace(0.5, 1.5, 41)
    # g at every sample.
    vals = np.stack([g(lam0 * f) for f in fracs], axis=1)  # (N, S)
    # Sign of g.
    sign = np.signbit(vals)
    # Where the sign changes = the ray crosses the surface.
    change = sign[:, 1:] != sign[:, :-1]
    # crossing nearest the plane intersection (fraction 1.0, index 20)
    # Prefer the crossing nearest the plane.
    dist = np.abs(np.arange(len(fracs) - 1) + 0.5 - 20)
    # Index of that crossing.
    k = np.argmin(np.where(change, dist, np.inf), axis=1)
    # Rays that do cross.
    found = change[np.arange(len(pix)), k]
    # Bracket around the crossing.
    lo, hi = lam0 * fracs[k], lam0 * fracs[k + 1]
    # g at the lower end.
    g_lo = vals[np.arange(len(pix)), k]
    # Bisection: halve the bracket each time.
    for _ in range(iters):
        # Middle.
        mid = 0.5 * (lo + hi)
        # g there.
        g_mid = g(mid)
        # Same sign as the lower end: crossing is in the upper half.
        left = np.signbit(g_mid) == np.signbit(g_lo)
        # Move the lower end...
        lo = np.where(left, mid, lo)
        # ...and its g...
        g_lo = np.where(left, g_mid, g_lo)
        # ...or the upper end.
        hi = np.where(left, hi, mid)
    # Final distance along each ray.
    lam = 0.5 * (lo + hi)
    # Point in the surface frame...
    p = c_loc + lam[:, None] * d_loc
    # ...in world coordinates.
    out = p @ fit.axes + fit.origin
    # No crossing: NaN.
    out[~found] = np.nan
    # 3D points on the surface.
    return out


def grid_in_quad(quad: np.ndarray, nx: int = 48, ny: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Image points of a bilinear nx x ny grid inside quad (tl, tr, br, bl) and triangles."""
    # Grid parameters 0..1.
    s, t = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny))
    # As columns.
    s, t = s.ravel()[:, None], t.ravel()[:, None]
    # Quad corners.
    tl, tr, br, bl = quad
    # Bilinear interpolation between the corners.
    pts = (1 - s) * (1 - t) * tl + s * (1 - t) * tr + s * t * br + (1 - s) * t * bl
    # Two triangles per grid square.
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            # Top-left vertex.
            a = j * nx + i
            # Its triangles.
            tris += [(a, a + 1, a + nx), (a + 1, a + nx + 1, a + nx)]
    # Grid points and triangles.
    return pts.astype(np.float64), np.array(tris, np.int32)


# ------------------------------------------------------------------------------------- ARAP


def _local_frames(X: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Each triangle's vertices in its own 2D isometric frame: (T, 3, 2)."""
    # Triangle vertices in 3D.
    p0, p1, p2 = X[tris[:, 0]], X[tris[:, 1]], X[tris[:, 2]]
    # First edge.
    e1 = p1 - p0
    # Its length.
    l1 = np.linalg.norm(e1, axis=1)
    # Local x axis along it.
    ex = e1 / l1[:, None]
    # Triangle normal.
    n = np.cross(e1, p2 - p0)
    # Local y axis: in the triangle's plane, perpendicular to x.
    ey = np.cross(n / np.linalg.norm(n, axis=1, keepdims=True), ex)
    # 2D coordinates of the three vertices.
    out = np.zeros((len(tris), 3, 2))
    # Second vertex on the x axis.
    out[:, 1, 0] = l1
    # Third vertex: projections on x...
    out[:, 2, 0] = np.einsum("ij,ij->i", p2 - p0, ex)
    # ...and y.
    out[:, 2, 1] = np.einsum("ij,ij->i", p2 - p0, ey)
    # Each triangle flattened exactly (same edge lengths).
    return out


def _cotangents(x: np.ndarray) -> np.ndarray:
    """(T, 3) cotangent of the angle at each vertex of 2D triangles (T, 3, 2)."""
    # Cotangents per vertex.
    cots = np.zeros((len(x), 3))
    # For each corner of the triangle:
    for k in range(3):
        # the corner and the other two vertices,
        a, b, c = x[:, k], x[:, (k + 1) % 3], x[:, (k + 2) % 3]
        # the two edges from it,
        u, v = b - a, c - a
        # twice the area (sine part),
        cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) + 1e-12
        # dot / cross = cotangent of the angle.
        cots[:, k] = np.einsum("ij,ij->i", u, v) / cross
    # Weights used by ARAP.
    return cots


def arap_flatten(
    X: np.ndarray, tris: np.ndarray, init_uv: np.ndarray, iters: int = 200, tol: float = 1e-5
) -> tuple[np.ndarray, float]:
    """ARAP parameterisation. Returns (uv (N, 2), stretch = RMS relative edge-length error).

    Local/global iterations run until the largest vertex move is below ``tol`` x the mesh size
    (at most ``iters``). Starting from the projection onto the page's best-fit plane, a strongly
    curled page needs ~100 iterations; stopping at 25 left curl2 pages visibly sheared.
    Degenerate input (non-finite vertices, e.g. rays that missed the surface) gives stretch inf.
    Zero-area triangles get zero weight.
    """
    # Number of vertices.
    n = len(X)
    # Bad input: give up.
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(init_uv)):
        return init_uv.astype(np.float64), float("inf")
    # Each triangle's ideal (undistorted) 2D shape.
    loc = _local_frames(X, tris)
    # Cotangent weights.
    cot = _cotangents(loc)
    # Twice each triangle's area.
    area2 = np.abs(loc[:, 1, 0] * loc[:, 2, 1] - loc[:, 1, 1] * loc[:, 2, 0])
    # Ignore broken or zero-area triangles.
    valid = np.isfinite(loc).all(axis=(1, 2)) & (area2 > 1e-9 * (np.median(area2) + 1e-12))
    # Zero them out.
    loc[~valid] = 0.0
    cot[~valid] = 0.0
    # half-edge (i, j) opposite vertex k has weight cot at k
    # Sparse matrix entries.
    rows, cols, vals = [], [], []
    # The three edges (a, b) and the vertex k opposite each.
    edges = [(1, 2, 0), (2, 0, 1), (0, 1, 2)]
    # Build the cotangent Laplacian L:
    for a, b, k in edges:
        # edge vertices and weight,
        i, j, w = tris[:, a], tris[:, b], np.clip(cot[:, k], 0, 1e3)  # clip keeps L well-posed
        # four entries per edge.
        rows += [i, j, i, j]
        cols += [j, i, i, j]
        vals += [-w, -w, w, w]
    # Assemble the sparse matrix.
    L = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    # Editable format.
    L = L.tolil()
    L[0, :] = 0  # pin vertex 0 (removes the translation freedom)
    L[0, 0] = 1
    # Tiny regularisation.
    L = L + sp.identity(n, format="lil") * 1e-9  # keeps isolated vertices solvable
    # Factorise once (L does not change between iterations).
    try:
        solve = factorized(L.tocsc())
    # Singular: broken mesh.
    except RuntimeError:  # singular system: a broken mesh
        return init_uv.astype(np.float64), float("inf")
    # Start from the initial flat layout.
    uv = init_uv.astype(np.float64).copy()
    # Mesh size, for the stopping test.
    size = float(np.linalg.norm(uv.max(0) - uv.min(0))) + 1e-12
    # Alternate local and global steps:
    for _ in range(iters):
        # local step: best rotation per triangle (orthogonal Procrustes)
        # current 2D triangles,
        cur = uv[tris]  # (T, 3, 2)
        # covariance per triangle between current and ideal edges,
        S = np.zeros((len(tris), 2, 2))
        # summed over the three edges,
        for a, b, k in edges:
            # current edge,
            du = cur[:, a] - cur[:, b]
            # ideal edge,
            dx = loc[:, a] - loc[:, b]
            # weighted outer product.
            S += np.clip(cot[:, k], 0, 1e3)[:, None, None] * np.einsum("ti,tj->tij", du, dx)
        # SVD of S gives the best rotation...
        U, _, Vt = np.linalg.svd(S)
        # ...R = U V^T,
        Rt = U @ Vt
        # but fix reflections (det < 0)
        bad = np.linalg.det(Rt) < 0
        # by flipping one axis.
        U[bad, :, 1] *= -1
        # Corrected rotations.
        Rt = U @ Vt
        # global step: L uv = b
        # Right-hand side of L uv = b.
        rhs = np.zeros((n, 2))
        # For each edge:
        for a, b, k in edges:
            # weight,
            w = np.clip(cot[:, k], 0, 1e3)[:, None]
            # rotated ideal edge,
            d = np.einsum("tij,tj->ti", Rt, loc[:, a] - loc[:, b]) * w
            # added to one end...
            np.add.at(rhs, tris[:, a], d)
            # ...and subtracted from the other.
            np.add.at(rhs, tris[:, b], -d)
        # Keep the pinned vertex where it is.
        rhs[0] = uv[0]
        # Solve for u and v.
        new = np.column_stack([solve(rhs[:, 0]), solve(rhs[:, 1])])
        # Largest vertex move this iteration.
        moved = float(np.abs(new - uv).max())
        # Update.
        uv = new
        # Converged.
        if moved < tol * size:
            break
    # Edge lengths in 3D...
    e3 = np.concatenate(
        [np.linalg.norm(X[tris[:, a]] - X[tris[:, b]], axis=1) for a, b, _ in edges]
    )
    # ...and after flattening.
    e2 = np.concatenate(
        [np.linalg.norm(uv[tris[:, a]] - uv[tris[:, b]], axis=1) for a, b, _ in edges]
    )
    # RMS relative length error: how much the paper had to stretch.
    stretch = float(np.sqrt(np.mean((e2 / np.maximum(e3, 1e-12) - 1) ** 2)))
    # Flat layout and stretch.
    return uv, stretch


# ------------------------------------------------------------------------------------- unwarp


def unwarp(
    image: np.ndarray,
    img_pts: np.ndarray,
    uv: np.ndarray,
    tris: np.ndarray,
    quad_idx: tuple[int, int, int, int],
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterise the flat mesh and sample ``image``. Returns (flat image, map_x, map_y).

    ``quad_idx`` are the vertex indices of the page's tl, tr, br, bl corners: the output is
    rotated so tl -> tr is horizontal, mirrored if needed so it reads the right way round, and
    ``scale`` sets output pixels per uv unit.
    """
    # Flat positions of the page corners.
    tl, tr, br, bl = (uv[i] for i in quad_idx)
    # Angle of the top edge.
    ang = np.arctan2(tr[1] - tl[1], tr[0] - tl[0])
    # Rotation that makes it horizontal.
    rot = np.array([[np.cos(-ang), -np.sin(-ang)], [np.sin(-ang), np.cos(-ang)]])
    # Rotate around the top-left corner.
    q = (uv - tl) @ rot.T
    # Upside-down mirror image: flip vertically.
    if q[quad_idx[3], 1] < 0:  # bottom-left above top-left: mirrored parameterisation
        q[:, 1] *= -1
    # Scale to output pixels.
    q *= scale
    # Shift so everything is positive.
    q -= q.min(axis=0)
    # Output size.
    w, h = (np.ceil(q.max(axis=0)) + 1).astype(int)
    # Triangle id per output pixel.
    ids = np.full((h, w), -1, np.int32)
    # Paint each triangle's id.
    for t in range(len(tris)):
        cv2.fillConvexPoly(ids, q[tris[t]].round().astype(np.int32), t)
    # Per-triangle vertex matrices [x y 1].
    m = np.concatenate([q[tris], np.ones((len(tris), 3, 1))], axis=2)
    # Skip degenerate ones.
    ok = np.abs(np.linalg.det(m)) > 1e-9
    # Affine map flat pixel -> image pixel per triangle.
    aff = np.zeros((len(tris), 2, 3))
    # Solve for all at once.
    aff[ok] = np.transpose(np.linalg.solve(m[ok], img_pts[tris[ok]]), (0, 2, 1))
    # Covered output pixels.
    ys, xs = np.nonzero(ids >= 0)
    # Their triangles' maps.
    a = aff[ids[ys, xs]]
    # Remap tables (-1 = none).
    map_x = np.full((h, w), -1, np.float32)
    map_y = np.full((h, w), -1, np.float32)
    # Source x for each pixel...
    map_x[ys, xs] = a[:, 0, 0] * xs + a[:, 0, 1] * ys + a[:, 0, 2]
    # ...and source y.
    map_y[ys, xs] = a[:, 1, 0] * xs + a[:, 1, 1] * ys + a[:, 1, 2]
    # Sample the photo: the flattened page (white outside).
    flat = cv2.remap(
        image,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    # Flat page and the maps back to the photo.
    return flat, map_x, map_y
