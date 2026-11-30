"""Synthetic training samples for document segmentation: photo + exact document mask (Phase 4).

Each sample is a random document (synthetic cheque, invoice-like page or plain printed sheet,
in white or tinted paper) seen in perspective on a hard background
(:mod:`findoc.synth.backgrounds`), with lighting gradients, shadows, an optional thumb, blur,
noise and JPEG compression. The label is the **whole** document quadrilateral (also under a
thumb), because what the pipeline needs downstream is the page outline, not just its visible
pixels.

Documents are rendered once into a small pool and reused with fresh geometry and
backgrounds, so generating a sample costs only a perspective warp and a few filters.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Sample record.
from dataclasses import dataclass

# Fixed "today" for rendered cheques.
from datetime import date

# OpenCV: warping, drawing, JPEG.
import cv2

# NumPy: random numbers and arrays.
import numpy as np

# Background surfaces.
from findoc.synth.backgrounds import background

# Cheque renderer.
from findoc.synth.cheque import render_cheque

# Printed-page renderer.
from findoc.synth.photo import render_page

# Paper colours: white and pale tints.
PAPER_TINTS = (  # BGR multipliers
    (1.0, 1.0, 1.0),
    (0.93, 0.98, 1.0),  # cream
    (0.97, 0.93, 1.0),  # pink
    (1.0, 0.97, 0.92),  # blue
    (0.93, 1.0, 0.95),  # green
)


# One training image for the U-Net with its answer.
@dataclass
class SegSample:
    image: np.ndarray  # BGR uint8
    mask: np.ndarray  # uint8, 255 inside the document
    corners: np.ndarray  # (4, 2) tl, tr, br, bl in image pixels
    # Which background kind.
    background: str
    # A thumb covers part of it.
    occluded: bool
    partial: bool = False  # the document runs off the frame (corners may lie outside it)


def plain_sheet(rng: np.random.Generator) -> np.ndarray:
    """A plain printed sheet: few lines of text, sometimes nearly blank."""
    # Sheet height.
    h = int(rng.integers(500, 900))
    # Width from a typical shape (A4 portrait/landscape, long, square).
    w = int(h * rng.choice([0.71, 1.41, 2.2, 1.0]))
    # Off-white page.
    page = np.full((h, w, 3), rng.uniform(235, 252), np.float32)
    # 0 to 11 lines of "text" as bars.
    for i in range(int(rng.integers(0, 12))):
        # Line position.
        y = int(40 + i * rng.uniform(30, 60))
        # Off the bottom: stop.
        if y > h - 20:
            break
        # Line length.
        x1 = int(rng.uniform(20, 0.6 * w))
        # Draw a dark bar.
        cv2.line(
            page,
            (20, y),
            (x1, y),
            tuple(float(v) for v in rng.uniform(20, 90, 3)),
            int(rng.integers(2, 6)),
        )
    # 8-bit image.
    return np.clip(page, 0, 255).astype(np.uint8)


def document_pool(seed: int = 0, n: int = 48) -> list[np.ndarray]:
    """Rendered documents to reuse across samples: cheques, pages and plain sheets."""
    # Seeded generator.
    rng = np.random.default_rng(seed)
    # Rendered documents.
    pool = []
    # Cycle through three kinds of document.
    for i in range(n):
        kind = i % 3
        # A cheque.
        if kind == 0:
            doc, _ = render_cheque(rng, today=date(2026, 11, 17))
        # A printed page.
        elif kind == 1:
            doc = render_page(rng)
        # A plain sheet.
        else:
            doc = plain_sheet(rng)
        # Random paper tint...
        tint = np.array(PAPER_TINTS[int(rng.integers(0, len(PAPER_TINTS)))], np.float32)
        # ...applied, and stored.
        pool.append(np.clip(doc.astype(np.float32) * tint, 0, 255).astype(np.uint8))
    # The documents.
    return pool


def _partial_quad(rng: np.random.Generator, w: int, h: int, aspect: float) -> np.ndarray:
    """A document that runs off the frame: larger than the frame and/or pushed past one edge."""
    # Start from a normal quad.
    quad = _quad(rng, w, h, aspect)
    # Its centre.
    centre = quad.mean(0)
    quad = centre + (quad - centre) * rng.uniform(1.0, 1.8)  # possibly bigger than the frame
    # Edge to push past.
    side = int(rng.integers(0, 4))  # push it past one edge
    # How far past (15-45% of its size).
    shift = rng.uniform(0.15, 0.45)
    # Current extent.
    lo, hi = quad.min(0), quad.max(0)
    # Past the left edge,
    if side == 0:
        quad[:, 0] -= lo[0] + shift * (hi[0] - lo[0])
    # right edge,
    elif side == 1:
        quad[:, 0] += (w - hi[0]) + shift * (hi[0] - lo[0])
    # top edge,
    elif side == 2:
        quad[:, 1] -= lo[1] + shift * (hi[1] - lo[1])
    # or bottom edge.
    else:
        quad[:, 1] += (h - hi[1]) + shift * (hi[1] - lo[1])
    # Float corners.
    return quad.astype(np.float32)


def _quad(rng: np.random.Generator, w: int, h: int, aspect: float) -> np.ndarray:
    """A random perspective quadrilateral of the given aspect, fully inside a w x h frame."""
    # Document covers 15-75% of the frame.
    frac = rng.uniform(0.15, 0.75)
    # Width and height with the right aspect and area.
    qw, qh = np.sqrt(frac * w * h * aspect), np.sqrt(frac * w * h / aspect)
    # Rectangle corners around the origin.
    base = np.array([[-qw, -qh], [qw, -qh], [qw, qh], [-qw, qh]], np.float32) / 2
    # Mostly small rotations; sometimes about 90 degrees.
    a = np.deg2rad(rng.uniform(-25, 25) if rng.random() < 0.8 else rng.uniform(65, 115))
    # 2D rotation matrix.
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    # Rotate.
    quad = base @ rot.T
    quad += rng.uniform(-0.08, 0.08, (4, 2)).astype(np.float32) * [qw, qh]  # perspective
    extent = quad.max(0) - quad.min(0)  # fit the *rotated* shape inside the frame
    # Shrink if needed to fit.
    quad *= min(1.0, 0.94 * w / extent[0], 0.94 * h / extent[1])
    # Extent.
    lo, hi = quad.min(0), quad.max(0)
    # Random position that keeps it inside the frame.
    cx = rng.uniform(-lo[0] + 2, w - hi[0] - 2)
    cy = rng.uniform(-lo[1] + 2, h - hi[1] - 2)
    # Move it there.
    return (quad + np.array([cx, cy], np.float32)).astype(np.float32)


def _order(quad: np.ndarray) -> np.ndarray:
    # Imported here to avoid a cycle.
    from findoc.preprocess.detect import order_corners

    # Standard corner order.
    return order_corners(quad)


def make_sample(
    rng: np.random.Generator,
    pool: list[np.ndarray],
    size: tuple[int, int] = (512, 384),
    kind: str | None = None,
    partial_rate: float = 0.2,
) -> SegSample:
    """One training sample. ``size`` = (width, height); aspect is randomised around it.

    With probability ``partial_rate`` the document runs off the frame; its mask then reaches the
    image border, which teaches the network to mark paper all the way to the edge so that the
    pipeline can tell a cut-off document from a whole one (found with real videos: a model
    trained only on whole documents outlined the visible part of a cut-off cheque as if it were
    complete).
    """
    # Frame size.
    w, h = size
    if rng.random() < 0.5:  # landscape or portrait frames
        w, h = h, w
    # Background image and its kind.
    bg, bg_kind = background(rng, w, h, kind)
    # Pick a document.
    doc = pool[int(rng.integers(0, len(pool)))]
    # Sometimes rotated 90 degrees.
    if rng.random() < 0.15:
        doc = cv2.rotate(doc, cv2.ROTATE_90_CLOCKWISE)
    # Document size.
    dh, dw = doc.shape[:2]
    # Run it off the frame for 20% of samples.
    partial = bool(rng.random() < partial_rate)
    # Where its corners land.
    quad = _partial_quad(rng, w, h, dw / dh) if partial else _quad(rng, w, h, dw / dh)
    # Its own corners.
    src = np.array([[0, 0], [dw - 1, 0], [dw - 1, dh - 1], [0, dh - 1]], np.float32)
    # Homography document -> frame.
    hmat = cv2.getPerspectiveTransform(src, quad)
    # Document warped into the frame.
    warped = cv2.warpPerspective(doc, hmat, (w, h), flags=cv2.INTER_AREA).astype(np.float32)
    # Where the document covers the frame (1 inside, 0 outside, soft at edges).
    alpha = cv2.warpPerspective(np.ones((dh, dw), np.float32), hmat, (w, h))[..., None]
    # Composite document over background.
    img = bg.astype(np.float32) * (1 - alpha) + warped * alpha

    # Thumb in 25% of samples.
    occluded = bool(rng.random() < 0.25)
    if occluded and not partial:  # a thumb holding the document by a corner or edge
        # A corner to hold.
        c = quad[int(rng.integers(0, 4))]
        # Direction towards the centre.
        d = quad.mean(0) - c
        # Thumb position near that corner.
        centre = c + d * rng.uniform(0.0, 0.15)
        # Thumb size.
        axes = (int(min(w, h) * rng.uniform(0.04, 0.08)), int(min(w, h) * rng.uniform(0.08, 0.16)))
        # Thumb pointing inwards.
        ang = float(np.degrees(np.arctan2(d[1], d[0])) + 90 + rng.uniform(-30, 30))
        # Skin-like colour.
        tone = tuple(float(v) for v in np.array([120, 150, 200]) + rng.uniform(-30, 30, 3))
        # Draw the thumb.
        cv2.ellipse(img, tuple(int(v) for v in centre), axes, ang, 0, 360, tone, -1)

    # lighting: gradient and soft shadow over everything
    # Coordinate grids 0..1.
    gx, gy = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    # Light direction.
    t = rng.uniform(0, 2 * np.pi)
    # Brightness ramp in that direction.
    grad = np.cos(t) * gx + np.sin(t) * gy
    # Overall brightness with the ramp.
    light = rng.uniform(0.65, 0.9) + rng.uniform(0.1, 0.35) * (grad - grad.min()) / (
        np.ptp(grad) + 1e-6
    )
    # Half the samples get a soft round shadow.
    if rng.random() < 0.5:
        # Shadow position and size.
        sx, sy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.15, 0.4) * max(w, h)
        # Darken with a Gaussian-shaped shadow.
        light *= 1 - rng.uniform(0.1, 0.4) * np.exp(
            -(((gx * w - sx) ** 2 + (gy * h - sy) ** 2) / (2 * r**2))
        )
    # Apply lighting.
    img *= light[..., None]
    img *= rng.uniform(0.85, 1.15, 3)  # white balance
    # Sensor noise.
    img += rng.normal(0, rng.uniform(1, 6), img.shape).astype(np.float32)
    # 8-bit.
    img = np.clip(img, 0, 255).astype(np.uint8)
    # Some blur.
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2.0))
    # JPEG compression at random quality, as from a phone.
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 95))])
    # Decode back.
    if ok:
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    # Ground-truth mask...
    mask = np.zeros((h, w), np.uint8)
    # ...255 inside the document.
    cv2.fillPoly(mask, [quad.round().astype(np.int32)], 255)  # clipped to the frame if partial
    # Image, mask, corners and labels.
    return SegSample(img, mask, _order(quad), bg_kind, occluded and not partial, partial)
