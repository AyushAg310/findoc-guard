"""Curved documents as developable surfaces, and rendering them with exact ground truth (Phase 5).

Paper bends but does not stretch. Mathematically, a bent sheet is a **developable surface**: it
can be unrolled onto a plane with no distortion, so every length measured *on* the paper is
preserved. The simplest developable surfaces, and the ones that describe a curled, folded or
wavy cheque lying on a desk, are **generalised cylinders**: pick a direction ``a`` in the sheet;
every line of the sheet perpendicular to ``a`` stays straight, and the sheet bends only along
``a``, following a planar profile curve.

The profile is described by its **curvature** k(u) along the arc length u (distance measured on
the paper from the sheet's centre along ``a``). Integrating the curvature gives the tangent angle,
and integrating the tangent gives the curve:

    phi(u) = int_0^u k(s) ds,   x(u) = int_0^u cos(phi),   z(u) = -int_0^u sin(phi)

Because the curve is parametrised by arc length, the mapping from paper to 3D is an exact
isometry. That gives exact ground truth for Phase 5: the true "flattened" document is simply the
original texture.

* ``curl``: one or both ends lift with radius R beyond a distance from the centre (receipts and
  cheques straight out of a wallet);
* ``fold``: a crease of angle alpha with a small rounding radius (a cheque folded in half);
* ``wave``: gentle waviness (paper that got damp).

World coordinates follow :mod:`findoc.synth.camera`: the desk is the plane Z = 0, the camera is
at negative Z looking towards +Z, so "up, towards the camera" is negative Z.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Records for the bend and the surface.
from dataclasses import dataclass, field

# OpenCV: rasterising triangles, remapping.
import cv2

# NumPy: geometry.
import numpy as np

# Pinhole projection.
from findoc.synth.camera import project


# How the paper is bent.
@dataclass
class Bend:
    kind: str = "flat"  # flat | curl | curl2 | fold | wave
    angle_deg: float = 0.0  # bend direction in the sheet (0 = along the width)
    radius: float = 400.0  # curl radius (texture pixels)
    start: float = 0.2  # curl/fold position as a fraction of the half-length from the centre
    fold_deg: float = 30.0  # fold angle
    fold_radius: float = 20.0  # rounding of the crease
    amplitude: float = 0.0004  # wave curvature amplitude (1/px)
    # Wave length in pixels.
    wavelength: float = 600.0

    # Curvature (1 / radius) at each position u along the bend direction.
    def curvature(self, u: np.ndarray, half: float) -> np.ndarray:
        # Flat by default.
        k = np.zeros_like(u)
        # Where the curl or fold starts.
        u0 = self.start * half
        # Curve with constant radius after u0.
        if self.kind == "curl":  # one end lifts
            k[u > u0] = 1.0 / self.radius
        # Curve both ends, in opposite senses.
        elif self.kind == "curl2":  # both ends lift
            k[u > u0] = 1.0 / self.radius
            k[u < -u0] = -1.0 / self.radius
        # A tight bend over a short length = a crease.
        elif self.kind == "fold":
            # Arc length of the crease.
            length = np.deg2rad(self.fold_deg) * self.fold_radius
            # High curvature only along the crease.
            k[(u > u0) & (u < u0 + length)] = 1.0 / self.fold_radius
        # Gentle waves.
        elif self.kind == "wave":
            k = self.amplitude * np.cos(2 * np.pi * u / self.wavelength)
        # Curvature profile.
        return k


# A bent sheet of paper.
@dataclass
class DocSurface:
    """A document of size (width, height) texture pixels bent by ``bend``, resting on the desk."""

    # Size in texture pixels.
    width: int
    height: int
    # How it is bent.
    bend: Bend = field(default_factory=Bend)
    # Cached cross-section of the bent sheet.
    _profile: tuple[np.ndarray, np.ndarray, np.ndarray] | None = field(default=None, repr=False)

    def _curve(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Compute the cross-section once.
        if self._profile is None:
            # Bend direction.
            a = np.deg2rad(self.bend.angle_deg)
            # Half the sheet's extent along that direction (plus a margin).
            half = 0.5 * (abs(self.width * np.cos(a)) + abs(self.height * np.sin(a))) + 2
            # Arc-length samples along the sheet.
            u = np.linspace(-half, half, 4001)
            # Sample spacing.
            du = u[1] - u[0]
            # Curvature at each sample.
            k = self.bend.curvature(u, half)
            # The middle stays flat and fixed.
            mid = len(u) // 2
            # Tangent angle: integral of curvature...
            phi = np.zeros_like(u)
            # ...going right from the middle...
            phi[mid + 1 :] = np.cumsum(k[mid + 1 :]) * du
            # ...and going left.
            phi[:mid] = -np.cumsum(k[:mid][::-1])[::-1] * du
            # Horizontal and vertical positions of the cross-section:
            x = np.zeros_like(u)
            z = np.zeros_like(u)
            # integrate the unit tangent (cos, -sin) to the right,
            x[mid + 1 :] = np.cumsum(np.cos(phi[mid + 1 :])) * du
            z[mid + 1 :] = -np.cumsum(np.sin(phi[mid + 1 :])) * du
            # and to the left. Arc length is preserved, as for real paper.
            x[:mid] = -np.cumsum(np.cos(phi[:mid][::-1]))[::-1] * du
            z[:mid] = np.cumsum(np.sin(phi[:mid][::-1]))[::-1] * du
            # Cache it.
            self._profile = (u, x, z)
        # (arc length, x, z) tables.
        return self._profile

    def points(self, st: np.ndarray) -> np.ndarray:
        """Texture coordinates (N, 2) in pixels, origin top-left -> world points (N, 3)."""
        # Cross-section tables.
        u_tab, x_tab, z_tab = self._curve()
        # Bend direction.
        a = np.deg2rad(self.bend.angle_deg)
        # Unit vectors along and across the bend.
        da, dp = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        # Texture coordinates relative to the sheet centre.
        p = st - np.array([self.width / 2, self.height / 2])
        # Position along and across the bend.
        u, v = p @ da, p @ dp
        # Bent position along the bend direction...
        x = np.interp(u, u_tab, x_tab)
        # ...and height.
        z = np.interp(u, u_tab, z_tab)
        # Back to world x, y.
        xy = x[:, None] * da + v[:, None] * dp
        # World points (x, y, z).
        return np.column_stack([xy, z])

    def lift(self) -> float:
        """Height of the highest point above the desk (texture pixels)."""
        # A coarse grid of points.
        g = self.grid(40, 20)[0]
        # Their heights.
        z = self.points(g)[:, 2]
        # Height range.
        return float(z.max() - z.min())

    def grid(self, nx: int = 64, ny: int = 32) -> tuple[np.ndarray, np.ndarray]:
        """Texture-space vertices (nx*ny, 2) and triangles (M, 3) of a regular mesh."""
        # Grid columns...
        xs = np.linspace(0, self.width - 1, nx)
        # ...and rows.
        ys = np.linspace(0, self.height - 1, ny)
        # Grid.
        gx, gy = np.meshgrid(xs, ys)
        # Vertices as (N, 2).
        st = np.column_stack([gx.ravel(), gy.ravel()])
        # Two triangles per grid square.
        tris = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                # Top-left vertex of this square.
                a = j * nx + i
                # Its two triangles.
                tris += [(a, a + 1, a + nx), (a + 1, a + nx + 1, a + nx)]
        # Vertices and triangles.
        return st, np.array(tris, np.int32)

    def mesh(self, nx: int = 64, ny: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(texture vertices, world vertices resting on the desk, triangles)."""
        # Texture grid.
        st, tris = self.grid(nx, ny)
        # Bent 3D positions.
        world = self.points(st)
        world[:, 2] -= world[:, 2].max()  # lowest point touches the desk (Z = 0)
        # Texture, world, triangles.
        return st, world, tris


def _triangle_shading(world: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Lambertian shading per triangle from a light above and slightly to the side."""
    # Two triangle edges.
    e1 = world[tris[:, 1]] - world[tris[:, 0]]
    e2 = world[tris[:, 2]] - world[tris[:, 0]]
    # Normal (perpendicular to both edges)...
    n = np.cross(e1, e2)
    # ...as a unit vector...
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    n *= np.sign(-n[:, 2:3] + 1e-12)  # point towards the camera side (negative Z)
    # Light direction.
    light = np.array([0.35, -0.3, -1.0])
    # Unit length.
    light /= np.linalg.norm(light)
    # Brightness: 72% ambient plus up to 28% depending on angle to the light.
    return 0.72 + 0.28 * np.clip(n @ light, 0, 1)


def render_surface(
    texture: np.ndarray,
    st: np.ndarray,
    world: np.ndarray,
    tris: np.ndarray,
    K: np.ndarray,  # noqa: N803
    pose,  # noqa: ANN001 - findoc.synth.camera.Pose
    background: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw the textured mesh over ``background`` (same size). Returns (image, document mask).

    Rasterisation by triangle IDs: triangles are painted far-to-near (painter's algorithm) into an
    integer ID image; every covered pixel then maps back to texture coordinates through its
    triangle's affine map, and the texture is sampled once with ``cv2.remap``.
    """
    # Output size.
    h, w = background.shape[:2]
    # Mesh vertices projected into the image.
    img_pts = project(K, pose, world).astype(np.float32)
    # Distance of each vertex from the camera.
    depth = (world @ pose.R.T + pose.t)[:, 2]
    order = np.argsort(-depth[tris].mean(axis=1))  # far first
    # Triangle id per pixel (-1 = none).
    ids = np.full((h, w), -1, np.int32)
    # Paint triangles far to near; nearer ones overwrite.
    for t in order:
        cv2.fillConvexPoly(ids, img_pts[tris[t]].round().astype(np.int32), int(t))
    # Pixels covered by paper.
    covered = ids >= 0
    # Paper not visible.
    if not covered.any():
        return background.copy(), covered
    # per-triangle affine map image -> texture, solved for all triangles at once:
    # [x y 1] @ A^T = [s t] for the three vertices
    # Vertex matrices [x y 1] for every triangle.
    m = np.concatenate([img_pts[tris].astype(np.float64), np.ones((len(tris), 3, 1))], axis=2)
    # Determinants.
    det = np.linalg.det(m)
    ok = np.abs(det) > 1e-6  # skip degenerate (edge-on) triangles
    # Affine maps (2 x 3) per triangle.
    aff = np.zeros((len(tris), 2, 3), np.float64)
    # Solve for all triangles at once.
    aff[ok] = np.transpose(np.linalg.solve(m[ok], st[tris[ok]].astype(np.float64)), (0, 2, 1))
    # Covered pixels.
    ys, xs = np.nonzero(covered)
    # Their triangle ids.
    tid = ids[ys, xs]
    # Their triangles' maps.
    a = aff[tid]
    # Texture x for each pixel.
    tx = a[:, 0, 0] * xs + a[:, 0, 1] * ys + a[:, 0, 2]
    # Texture y.
    ty = a[:, 1, 0] * xs + a[:, 1, 1] * ys + a[:, 1, 2]
    # Remap tables (-1 = outside).
    map_x = np.full((h, w), -1, np.float32)
    map_y = np.full((h, w), -1, np.float32)
    # Fill covered pixels.
    map_x[ys, xs], map_y[ys, xs] = tx, ty
    # Sample the texture once for all pixels.
    doc = cv2.remap(texture, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Shading per pixel...
    shade = np.ones((h, w), np.float32)
    # ...from its triangle.
    shade[ys, xs] = _triangle_shading(world, tris)[tid]
    # Start from the background.
    out = background.astype(np.float32)
    # Paper mask.
    m = covered[..., None]
    # Paper pixels: shaded texture; others: background.
    out = np.where(m, doc.astype(np.float32) * shade[..., None], out)
    # Image and mask.
    return np.clip(out, 0, 255).astype(np.uint8), covered


# Bend types used in evaluation.
BEND_KINDS = ("flat", "wave", "curl", "curl2", "fold")


def random_bend(kind: str, rng: np.random.Generator) -> Bend:
    """A random bend of the given kind, in the ranges used by the Phase 5 evaluation: gentle
    waves, one or both ends curled with radius 0.6-1.5 page widths, or a 15-40 degree fold."""
    # Bend direction: straight or slightly skewed.
    angle = float(rng.choice([0.0, rng.uniform(-12, 12)]))
    # Gentle waves.
    if kind == "wave":
        return Bend(
            "wave", angle, amplitude=rng.uniform(0.001, 0.002), wavelength=rng.uniform(550, 800)
        )
    # One end curled.
    if kind == "curl":
        return Bend("curl", angle, radius=rng.uniform(600, 1100), start=rng.uniform(0.2, 0.5))
    # Both ends curled.
    if kind == "curl2":
        return Bend("curl2", angle, radius=rng.uniform(900, 1500), start=rng.uniform(0.3, 0.6))
    # A fold of 15-40 degrees.
    if kind == "fold":
        return Bend(
            "fold",
            angle,
            fold_deg=rng.uniform(15, 40),
            start=rng.uniform(-0.2, 0.2),
            fold_radius=25,
        )
    # Unknown kind.
    if kind != "flat":
        raise ValueError(f"unknown bend {kind!r}; expected one of {BEND_KINDS}")
    # Flat.
    return Bend("flat")
