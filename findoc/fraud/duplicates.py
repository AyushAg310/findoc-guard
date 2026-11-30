"""Duplicate presentation: has this cheque been seen before? (Phase 6, SRS 10.5 DUPLICATE)

The classic fraud is presenting the *same* cheque twice: at two banks, by photo after the paper
was already deposited, or as a fresh photo of a copy. Two photos of one cheque differ in angle,
light and blur, so comparing whole images fails; comparing two *different* cheques of the same
bank is misleading too, because the printed template (logo, lines, pattern) is identical.

What is unique to one cheque is its **handwriting**. Phase 2 already registers the cheque to
its bank template and subtracts the template (``ink_mask``), leaving only the ink: payee,
amount, date and signature as written on this leaf. For each indexed cheque the index keeps the
**SIFT keypoints and descriptors of that ink image**. A new cheque is compared with every indexed
cheque of the same bank by matching descriptors and fitting one homography with RANSAC; inlier
count and inlier ratio decide. On synthetic cheques a second photo of the same leaf gave
232-305 inliers, two different leaves at most 90 (``experiments/phase6_fraud_eval.py``).

A perceptual hash of the ink image was tried as a fast pre-filter and dropped: every cheque has
its handwriting in the same boxes, so the hashes of different cheques were as close as those
of two photos of one cheque (Hamming distance 4-10 vs. 2-8 of 64 bits), and a filter that cannot
separate them could only hide true duplicates. Comparing against every same-bank entry costs a
few milliseconds each; a large deployment would add an approximate nearest-neighbour index
over the descriptors.

If OCR read the MICR line (cheque number + bank code + account), an identical MICR is also
reported, since it means the same leaf by definition.

The index is a folder (``FINDOC_DUPLICATE_INDEX``, default ``data/index``): ``index.json``
(one entry per cheque) and one ``.npz`` per cheque with its keypoints and descriptors. Cheques
are added explicitly (``findoc process ... --register``), never by default: a document should be
recorded only once it has been accepted. The folder holds data derived from real cheques when
used with them, so it is git-ignored and must stay private.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# The index file.
import json

# Timestamp when a cheque is added.
import time

# Records for index entries and matches.
from dataclasses import asdict, dataclass

# Index folder.
from pathlib import Path

# OpenCV: SIFT, matching, RANSAC homography.
import cv2

# NumPy: arrays and saving features.
import numpy as np

MIN_INLIERS = 150  # same cheque: >= 232 in the experiment; different cheques: <= 90
# At least 20% of keypoints must agree as well.
MIN_INLIER_RATIO = 0.2
# Keep at most 600 SIFT points per cheque (fast enough, plenty to decide).
MAX_KEYPOINTS = 600


def ink_image(registered: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Dark ink on white, template removed (template coordinates)."""
    # Imported here to avoid a circular import.
    from findoc.recognize.fields import ink_mask

    # Ink pixels (printed template removed).
    m = ink_mask(registered, reference)
    # Black ink on a white page.
    return np.where(m > 0, 0, 255).astype(np.uint8)


def ink_features(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Up to MAX_KEYPOINTS SIFT keypoints (N, 2) and descriptors (N, 128) on the ink."""
    # SIFT detector limited to MAX_KEYPOINTS.
    sift = cv2.SIFT_create(MAX_KEYPOINTS)
    # Keypoints and their 128-number descriptors.
    kp, des = sift.detectAndCompute(ink, None)
    # No ink features at all: return empty arrays.
    if des is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    # Keypoint positions and descriptors.
    return np.float32([k.pt for k in kp]), des.astype(np.float32)


def verify(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[int, float]:
    """(RANSAC inliers, inlier ratio) between two ink images' features."""
    # Positions and descriptors of both cheques.
    (pa, da), (pb, db) = a, b
    # Too few points to fit a homography.
    if len(da) < 8 or len(db) < 8:
        return 0, 0.0
    # Nearest-neighbour matches that pass Lowe's ratio test (clearly better than the second best).
    good = [
        m
        for m, *rest in cv2.BFMatcher().knnMatch(da, db, k=2)
        if rest and m.distance < 0.8 * rest[0].distance
    ]
    # Not enough matches.
    if len(good) < 8:
        return 0, 0.0
    # Matched positions in cheque A...
    src = pa[[m.queryIdx for m in good]]
    # ...and in cheque B.
    dst = pb[[m.trainIdx for m in good]]
    # RANSAC: the homography most matches agree with, and which matches agree (inliers).
    h, inl = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
    # No consistent homography.
    if h is None or inl is None:
        return 0, 0.0
    # Number of inliers.
    n = int(inl.sum())
    # Inliers and their share of the smaller keypoint set.
    return n, n / min(len(da), len(db))


# One cheque in the index.
@dataclass
class Entry:
    # Entry number, e.g. "000007".
    id: str
    # File it came from.
    source: str
    # Its bank.
    template_id: str
    # Its MICR line (cheque number etc.), if read.
    micr: str | None
    # Unix time it was added.
    added: float


# A comparison result against one indexed cheque.
@dataclass
class Match:
    entry: Entry
    inliers: int
    inlier_ratio: float
    # Same cheque number line as the indexed one.
    same_micr: bool

    # Duplicate if the MICR line matches, or enough ink features line up.
    @property
    def duplicate(self) -> bool:
        return self.same_micr or (
            self.inliers >= MIN_INLIERS and self.inlier_ratio >= MIN_INLIER_RATIO
        )


class DuplicateIndex:
    # Open the index folder and load its list of entries.
    def __init__(self, root: Path) -> None:
        self.root = root
        self.entries: list[Entry] = []
        f = root / "index.json"
        if f.is_file():
            self.entries = [Entry(**e) for e in json.loads(f.read_text(encoding="utf-8"))]

    # Number of indexed cheques.
    def __len__(self) -> int:
        return len(self.entries)

    def _features(self, entry_id: str) -> tuple[np.ndarray, np.ndarray]:
        # Load one entry's saved keypoints and descriptors.
        with np.load(self.root / f"{entry_id}.npz") as z:
            return z["points"], z["descriptors"]

    def add(self, source: str, template_id: str, ink: np.ndarray, micr: str | None = None) -> Entry:
        # Create the index folder if needed.
        self.root.mkdir(parents=True, exist_ok=True)
        # New entry with the next number and the current time.
        entry = Entry(
            id=f"{len(self.entries) + 1:06d}",
            source=source,
            template_id=template_id,
            micr=micr,
            added=round(time.time(), 1),
        )
        # Compute its ink features once...
        pts, des = ink_features(ink)
        # ...and save them, so later searches don't recompute.
        np.savez_compressed(self.root / f"{entry.id}.npz", points=pts, descriptors=des)
        # Add to the list...
        self.entries.append(entry)
        # ...and save the updated list.
        (self.root / "index.json").write_text(
            json.dumps([asdict(e) for e in self.entries], indent=1), encoding="utf-8"
        )
        # The new entry.
        return entry

    def search(self, template_id: str, ink: np.ndarray, micr: str | None = None) -> list[Match]:
        """Every indexed cheque of the same bank, verified by feature matching; best first."""
        # Features of the new cheque.
        feats = ink_features(ink)
        # Matches found.
        out = []
        # Compare with every indexed cheque...
        for e in self.entries:
            # ...of the same bank only (other banks cannot be the same cheque).
            if e.template_id != template_id:
                continue
            # Geometric verification.
            n, r = verify(feats, self._features(e.id))
            # Record the result.
            out.append(Match(e, n, r, bool(micr and e.micr == micr)))
        # Duplicates first, then by number of inliers.
        return sorted(out, key=lambda m: (-m.duplicate, -m.inliers))
