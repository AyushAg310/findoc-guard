"""Synthetic cheque photo datasets with ground truth for evaluation and demos."""

# Postpone evaluation of type hints.
from __future__ import annotations

# JSON: write the labels file.
import json

# asdict turns the truth dataclass into a plain dict for JSON.
from dataclasses import asdict

# Dates: "today" decides which cheques count as stale or post-dated.
from datetime import date

# Paths for the output folder.
from pathlib import Path

# OpenCV: homography and JPEG writing.
import cv2

# NumPy: random number generator and arrays.
import numpy as np

# Cheque renderer and the ground-truth record it returns.
from findoc.synth.cheque import ChequeTruth, render_cheque

# Places a flat page into a realistic photo (background, angle, lighting).
from findoc.synth.photo import photograph

# Kinds of fraud we can plant in a synthetic cheque.
FRAUD_KINDS = ("mismatch", "stale", "postdated", "unsigned")
CHEQUE_PHOTO_SIZE = (1600, 1200)  # landscape, like a phone held sideways
# The cheque covers between 35% and 60% of the photo width.
CHEQUE_FILL = (0.35, 0.6)


def cheque_photo(
    seed: int,
    fraud: str | None = None,
    today: date | None = None,
    blur_sigma: float = 0.0,
    bank: str | None = None,
) -> tuple[np.ndarray, ChequeTruth, np.ndarray]:
    """One synthetic cheque photo. Returns (photo, truth, page->photo homography)."""
    # A seeded generator: the same seed always gives the same cheque and photo.
    rng = np.random.default_rng(seed)
    # One True/False flag per fraud kind, e.g. {"mismatch": True, "stale": False, ...}.
    flags = {k: fraud == k for k in FRAUD_KINDS}
    # Draw the flat cheque image and its ground truth (payee, amount, date, boxes...).
    cheque, truth = render_cheque(rng, bank=bank, today=today, **flags)
    # Put the cheque into a photo; quad is where its four corners landed.
    photo, quad = photograph(
        cheque, rng, size=CHEQUE_PHOTO_SIZE, fill=CHEQUE_FILL, blur_sigma=blur_sigma
    )
    # Size of the flat cheque.
    h, w = cheque.shape[:2]
    # Its four corners, in the same order as quad.
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    # The exact homography from the flat page to the photo: the true answer for evaluation.
    page_to_photo = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
    return photo, truth, page_to_photo


def generate_cheques(
    n: int,
    out_dir: Path,
    seed: int = 0,
    blur_sigma: float = 0.0,
    fraud_rate: float = 0.4,
    today: date | None = None,
) -> list[Path]:
    """Write ``n`` cheque photos and labels.json (truth + page->photo homography)."""
    # Create the output folder if needed.
    out_dir.mkdir(parents=True, exist_ok=True)
    # A separate generator decides which cheques get fraud (offset seed so it differs).
    picker = np.random.default_rng(seed + 99_991)
    # File name -> ground truth.
    labels: dict[str, dict] = {}
    # Paths of the written photos.
    paths = []
    for i in range(n):
        # With probability fraud_rate, pick a random fraud kind; otherwise a clean cheque.
        fraud = str(picker.choice(FRAUD_KINDS)) if picker.random() < fraud_rate else None
        # Make the photo with its own seed.
        photo, truth, homography = cheque_photo(seed + i, fraud, today, blur_sigma)
        # Zero-padded name, e.g. cheque_0007.jpg.
        name = f"cheque_{seed + i:04d}.jpg"
        # Save as JPEG at quality 90, like a phone camera.
        cv2.imwrite(str(out_dir / name), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
        # Store the truth plus the homography (rounded to keep the file small).
        labels[name] = asdict(truth) | {"page_to_photo": homography.round(6).tolist()}
        paths.append(out_dir / name)
    # Write all labels in one JSON file next to the photos.
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    return paths
