"""Synthetic "phone photo of a document" generator with ground truth.

Renders a document page, then simulates taking a photo of it:

1. **Perspective**: choose four destination corners inside the frame (random tilt, scale,
   position) and warp the page with a homography. The corners are the ground truth for
   evaluating detection.
2. **Background**: a textured desk-like colour.
3. **Lighting**: multiply by a smooth gradient and an optional soft shadow, like a lamp on one
   side or a hand over the page.
4. **Sensor**: Gaussian noise, optional Gaussian blur (camera shake), JPEG compression.

Because every parameter is known, generated photos measure detection accuracy exactly
(see ``experiments/phase1_detection_eval.py``) and give tests realistic inputs.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# labels.json.
import json

# Photo parameters record.
from dataclasses import asdict, dataclass

# Output paths.
from pathlib import Path

# OpenCV: drawing, warping, JPEG.
import cv2

# NumPy: random numbers and pixels.
import numpy as np

# Font for synthetic text.
FONT = cv2.FONT_HERSHEY_SIMPLEX
# Words used for synthetic text lines.
WORDS = (
    "INVOICE",
    "PAYMENT",
    "AMOUNT",
    "TOTAL",
    "DATE",
    "ACCOUNT",
    "BRANCH",
    "RUPEES",
    "ONLY",
    "BEARER",
    "ORDER",
    "GST",
    "CHEQUE",
    "BANK",
    "LIMITED",
    "SERVICES",
    "PRIVATE",
    "SUPPLY",
    "QUANTITY",
    "RATE",
    "TAX",
    "NUMBER",
)


# How a synthetic photo was made (its ground truth).
@dataclass
class PhotoParams:
    corners: list[list[float]]  # ground-truth page corners in the photo (tl, tr, br, bl)
    # Blur applied.
    blur_sigma: float
    # Whether a shadow was added.
    shadow: bool
    # JPEG quality used.
    jpeg_quality: int
    # Seed that reproduces it.
    seed: int


def render_page(rng: np.random.Generator, width: int = 850, height: int = 1100) -> np.ndarray:
    """A white page with a header band, text lines and a table, like an invoice."""
    # White page.
    page = np.full((height, width, 3), 250, dtype=np.uint8)
    # Header box...
    cv2.rectangle(page, (40, 40), (width - 40, 130), (60, 60, 60), 2)
    # ...with a title.
    cv2.putText(page, "SYNTHETIC DOCUMENT", (60, 100), FONT, 1.3, (30, 30, 30), 3)
    # First text line.
    y = 190
    # 5 to 8 lines of random words.
    for _ in range(int(rng.integers(5, 9))):
        # Random words.
        text = " ".join(rng.choice(WORDS, size=int(rng.integers(3, 6))))
        # Draw the line.
        cv2.putText(page, text, (60, y), FONT, 0.8, (25, 25, 25), 2)
        # Next line.
        y += 48
    # Table starts below the text.
    top = y + 20
    # 6 x 4 table.
    rows, cols = 6, 4
    # Column width, row height.
    cw, rh = (width - 120) // cols, 44
    # Horizontal table lines.
    for r in range(rows + 1):
        cv2.line(page, (60, top + r * rh), (60 + cols * cw, top + r * rh), (80, 80, 80), 1)
    # Vertical table lines.
    for c in range(cols + 1):
        cv2.line(page, (60 + c * cw, top), (60 + c * cw, top + rows * rh), (80, 80, 80), 1)
    # Fill cells: a word in the first column, numbers elsewhere.
    for r in range(rows):
        for c in range(cols):
            val = str(int(rng.integers(1, 99999))) if c else str(rng.choice(WORDS))
            cv2.putText(page, val, (70 + c * cw, top + r * rh + 30), FONT, 0.6, (30, 30, 30), 1)
    # Total line below the table.
    total_y = top + rows * rh + 60
    # Random total.
    amount = int(rng.integers(1000, 999999))
    # Draw it.
    cv2.putText(page, f"TOTAL RS {amount:,}", (60, total_y), FONT, 1.0, (20, 20, 20), 2)
    # The page.
    return page


def _random_quad(
    rng: np.random.Generator, w: int, h: int, fill: tuple[float, float], aspect: float
) -> np.ndarray:
    """Four corners of a tilted page covering roughly ``fill`` of the frame.

    ``aspect`` is the page's width / height, preserved so the ground truth stays a true
    perspective view of the page.
    """
    # Share of the frame the page covers.
    frac = rng.uniform(*fill)
    # Page area in pixels.
    area = frac * w * h
    # Page width and height with the right aspect ratio.
    qw, qh = np.sqrt(area * aspect), np.sqrt(area / aspect)
    shrink = min(1.0, 0.9 * w / qw, 0.9 * h / qh)  # keep the page inside the frame
    # Apply the shrink.
    qw, qh = qw * shrink, qh * shrink
    # Centre, slightly off-centre.
    cx = w / 2 + rng.uniform(-0.08, 0.08) * w
    cy = h / 2 + rng.uniform(-0.06, 0.06) * h
    # Rectangle around the origin.
    base = np.array(
        [[-qw / 2, -qh / 2], [qw / 2, -qh / 2], [qw / 2, qh / 2], [-qw / 2, qh / 2]], np.float32
    )
    # Tilt up to 12 degrees.
    angle = np.deg2rad(rng.uniform(-12, 12))
    # Rotation matrix.
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], np.float32)
    # Rotate and move to the centre.
    quad = base @ rot.T + np.array([cx, cy], np.float32)
    quad += rng.uniform(-0.04, 0.04, size=(4, 2)).astype(np.float32) * [qw, qh]  # perspective
    # Keep corners inside the frame.
    quad[:, 0] = np.clip(quad[:, 0], 5, w - 6)
    quad[:, 1] = np.clip(quad[:, 1], 5, h - 6)
    # Ground-truth corners.
    return quad


def photograph(
    page: np.ndarray,
    rng: np.random.Generator,
    size: tuple[int, int] = (1200, 1600),
    fill: tuple[float, float] = (0.45, 0.75),
    blur_sigma: float = 0.0,
    shadow: bool = True,
    jpeg_quality: int = 90,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a phone photo of ``page``. Returns (photo, ground-truth corners).

    ``size`` is (width, height) of the photo; ``fill`` the range of page area / frame area.
    """
    # Photo size.
    w, h = size
    # Desk colour.
    bg_colour = rng.uniform(40, 120, size=3)
    # Canvas...
    photo = np.empty((h, w, 3), np.float32)
    # ...filled with the desk colour.
    photo[:] = bg_colour
    photo += rng.normal(0, 8, size=(h, w, 1)).astype(np.float32)  # desk texture

    # Page size.
    ph, pw = page.shape[:2]
    # Where the page will appear.
    quad = _random_quad(rng, w, h, fill, aspect=pw / ph)
    # Page corners.
    src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], np.float32)
    # Page -> photo.
    homography = cv2.getPerspectiveTransform(src, quad)
    # Page warped into the photo.
    warped = cv2.warpPerspective(page, homography, (w, h)).astype(np.float32)
    # Where the page is.
    mask = cv2.warpPerspective(np.ones((ph, pw), np.float32), homography, (w, h))[..., None]
    # Composite page over desk.
    photo = photo * (1 - mask) + warped * mask

    # Lighting: linear gradient across the frame plus an optional soft shadow blob.
    # Coordinate grids 0..1.
    gx, gy = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    # Light direction.
    direction = rng.uniform(0, 2 * np.pi)
    # Ramp in that direction...
    grad = np.cos(direction) * gx + np.sin(direction) * gy
    # ...normalised to 0..1.
    grad = (grad - grad.min()) / (np.ptp(grad) + 1e-6)
    # Brightness 70% to 100% across the frame.
    light = 0.7 + 0.3 * grad
    # Optional soft shadow.
    if shadow:
        # Shadow centre.
        sx, sy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        # Shadow radius.
        r = rng.uniform(0.15, 0.3) * max(w, h)
        # Darken up to 35% in a Gaussian blob.
        light *= 1 - 0.35 * np.exp(-(((gx * w - sx) ** 2 + (gy * h - sy) ** 2) / (2 * r**2)))
    # Apply lighting.
    photo *= light[..., None]

    photo += rng.normal(0, 3, size=photo.shape).astype(np.float32)  # sensor noise
    # 8-bit.
    photo = np.clip(photo, 0, 255).astype(np.uint8)
    # Optional blur.
    if blur_sigma > 0:
        photo = cv2.GaussianBlur(photo, (0, 0), blur_sigma)
    # JPEG compression.
    ok, buf = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    # Decode back.
    if ok:
        photo = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    # Photo and true corners.
    return photo, quad


def generate(
    n: int,
    out_dir: Path,
    seed: int = 0,
    blur_sigma: float = 0.0,
    size: tuple[int, int] = (1200, 1600),
) -> list[Path]:
    """Write ``n`` synthetic photos plus a ``labels.json`` with ground-truth corners."""
    # Create the folder.
    out_dir.mkdir(parents=True, exist_ok=True)
    # File name -> parameters.
    labels: dict[str, dict] = {}
    # Written files.
    paths: list[Path] = []
    # For each photo:
    for i in range(n):
        # its own seed,
        rng = np.random.default_rng(seed + i)
        # a page,
        page = render_page(rng)
        # shadow 60% of the time,
        shadow = bool(rng.random() < 0.6)
        # JPEG quality 75-94,
        quality = int(rng.integers(75, 95))
        # the photo.
        photo, quad = photograph(
            page, rng, size=size, blur_sigma=blur_sigma, shadow=shadow, jpeg_quality=quality
        )
        # File name.
        name = f"synth_{seed + i:04d}.jpg"
        path = out_dir / name
        # Save.
        cv2.imwrite(str(path), photo)
        # Record its ground truth.
        labels[name] = asdict(
            PhotoParams(quad.round(2).tolist(), blur_sigma, shadow, quality, seed + i)
        )
        paths.append(path)
    # Save all labels.
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    return paths
