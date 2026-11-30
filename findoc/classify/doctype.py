"""Document type from the flat page image: cheque, invoice, receipt or other (FR-EXT-01).

Different document types look different before a single word is read: a cheque is a wide,
tinted leaf with a printed security pattern; an invoice is a tall white A4 page with a ruled
table; a till receipt is a very narrow strip of short lines; other documents (letters, forms)
are pages of text. ``page_features`` turns a flat page into 641 numbers describing exactly that:

* **shape**: aspect ratio (width / height);
* **layout**: a 24x24 grey thumbnail (where the ink is), and ink profiles down the page (32
  rows) and across it (16 columns);
* **colour**: mean saturation and an 8-bin hue histogram of coloured pixels (cheque tints);
* **structure**: the fraction of pixels on long horizontal and vertical lines (tables, boxes),
  found by morphological opening with long thin kernels, and edge density.

A gradient-boosted tree classifier learns the classes from synthetic pages of each type
(``findoc classify train``, about a minute on a CPU), photographed and flattened back so they
look like the pipeline's flat pages. Like the tamper model, the file stays out of git.

The pipeline trusts the cheque template match (Phase 2) over this model for cheques, and
falls back to text cues ("TAX INVOICE", "GSTIN", "HSN") after OCR when no model is trained.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Saving and loading the model.
import pickle

# Training time.
import time

# Cache the loaded model.
from functools import lru_cache

# Model path.
from pathlib import Path

# OpenCV: resizing, colour, morphology, edges.
import cv2

# NumPy: features.
import numpy as np

# Document types the classifier knows.
CLASSES = ("cheque", "invoice", "receipt", "other")
# Bumped when features change, so old models are refused.
MODEL_VERSION = 1


def page_features(img: np.ndarray) -> np.ndarray:
    # Page size.
    h, w = img.shape[:2]
    # Grey version.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Longest side 256, aspect kept.
    small = cv2.resize(
        gray,
        (256, int(256 * h / w)) if w > h else (int(256 * w / h), 256),
        interpolation=cv2.INTER_AREA,
    )
    # Ink: pixels clearly darker than the paper.
    ink = (small < np.median(small) - 40).astype(np.float32)
    # 24x24 thumbnail: overall layout.
    thumb = cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    # Ink per row band (32 bands): where text lines are.
    rows = cv2.resize(ink.mean(axis=1, keepdims=True), (1, 32), interpolation=cv2.INTER_AREA)
    # Ink per column band (16 bands).
    cols = cv2.resize(ink.mean(axis=0, keepdims=True), (16, 1), interpolation=cv2.INTER_AREA)
    # Small HSV copy for colour features.
    hsv = cv2.cvtColor(cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    # Colour saturation 0..1.
    sat = hsv[..., 1].astype(np.float32) / 255
    # Pixels with noticeable colour.
    coloured = sat > 0.12
    # Histogram of hues among coloured pixels (cheques are tinted).
    hue = np.histogram(hsv[..., 0][coloured], bins=8, range=(0, 180))[0] / max(1, coloured.sum())
    # Binary ink.
    bw = (small < np.median(small) - 30).astype(np.uint8)
    # Long horizontal lines (tables, cheque lines).
    hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, max(8, small.shape[1] // 6)), np.uint8))
    # Long vertical lines (table columns).
    vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((max(8, small.shape[0] // 6), 1), np.uint8))
    # Edge pixels.
    edges = cv2.Canny(small, 80, 160)
    # One feature vector:
    return np.concatenate(
        [
            [
                # shape (cheques are wide, receipts tall),
                w / h,
                np.log(w / h),
                # colourfulness,
                sat.mean(),
                sat.std(),
                coloured.mean(),
                # amount of horizontal and vertical lines,
                hl.mean(),
                vl.mean(),
                # edge density and ink coverage,
                (edges > 0).mean(),
                ink.mean(),
            ],
            # hue histogram,
            hue,
            # thumbnail and ink profiles.
            thumb.ravel(),
            rows.ravel(),
            cols.ravel(),
        ]
    ).astype(np.float32)


def synthetic_page(cls: str, seed: int) -> np.ndarray:
    """A flat page of class ``cls`` as the pipeline would see it: rendered, photographed
    (perspective, light, noise, blur, JPEG) and flattened back with the true homography."""
    # Photo simulator.
    from findoc.synth.photo import photograph

    # Seeded per (seed, class).
    rng = np.random.default_rng((seed, CLASSES.index(cls)))
    # Cheque.
    if cls == "cheque":
        from findoc.synth.cheque import render_cheque

        page, _ = render_cheque(rng)
    # Invoice.
    elif cls == "invoice":
        from findoc.synth.invoice import render_invoice

        page, _, _ = render_invoice(rng)
    # Receipt.
    elif cls == "receipt":
        from findoc.synth.receipt import render_receipt

        page = render_receipt(rng)
    # "Other": a generic page...
    else:
        from findoc.synth.photo import render_page

        page = render_page(
            rng, width=int(rng.integers(700, 1000)), height=int(rng.integers(900, 1300))
        )
        # ...or a plain letter:
        if rng.random() < 0.5:  # a plain letter: lines of text, no table
            # blank page,
            page[:] = 250
            # first line,
            y = 120
            # lines of word-shaped blocks.
            while y < page.shape[0] - 80:
                # Line length.
                x1 = int(rng.integers(page.shape[1] // 2, page.shape[1] - 60))
                # Word blocks.
                for x in range(60, x1, int(rng.integers(30, 70))):
                    cv2.rectangle(
                        page, (x, y - 14), (x + int(rng.integers(15, 55)), y), (40, 40, 40), -1
                    )
                # Next line.
                y += int(rng.integers(30, 48))
    # Page size.
    ph, pw = page.shape[:2]
    # Landscape or portrait photo.
    size = (1600, 1200) if pw > ph else (1200, 1600)
    # Simulated phone photo.
    photo, quad = photograph(
        page, rng, size=size, fill=(0.35, 0.7), blur_sigma=float(rng.uniform(0, 1.2))
    )
    # Page corners.
    src = np.float32([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]])
    # Photo -> page (inverse of the true placement).
    hmat = cv2.getPerspectiveTransform(quad.astype(np.float32), src)
    # Limit the flat page to 1400 pixels.
    scale = min(1.0, 1400 / max(pw, ph))
    # Output size.
    out = (int(pw * scale), int(ph * scale))
    # Flatten back, as the pipeline would.
    return cv2.warpPerspective(photo, np.diag([scale, scale, 1]) @ hmat, out)


class DocTypeModel:
    # Wrap a trained classifier and its metadata.
    def __init__(self, classifier: object, meta: dict | None = None) -> None:
        self.classifier = classifier
        self.meta = meta or {}

    def predict(self, img: np.ndarray) -> tuple[str, float, dict[str, float]]:
        # Class probabilities for this page.
        p = self.classifier.predict_proba(page_features(img)[None])[0]
        # Class name -> probability.
        probs = {
            CLASSES[int(c)]: float(v) for c, v in zip(self.classifier.classes_, p, strict=True)
        }
        # Most likely class.
        best = max(probs, key=probs.get)
        # Label, its probability, all probabilities.
        return best, probs[best], probs

    def save(self, path: Path) -> Path:
        # Create the folder.
        path.parent.mkdir(parents=True, exist_ok=True)
        # Save version, classes, model and metadata.
        path.write_bytes(
            pickle.dumps(
                {
                    "version": MODEL_VERSION,
                    "classes": CLASSES,
                    "model": self.classifier,
                    "meta": self.meta,
                }
            )
        )
        return path

    @staticmethod
    def load(path: Path) -> DocTypeModel:
        # Read the file.
        data = pickle.loads(path.read_bytes())  # noqa: S301 - only load models you trained
        # Refuse a model from another version.
        if data.get("version") != MODEL_VERSION or tuple(data.get("classes", ())) != CLASSES:
            raise ValueError(f"{path} was trained by another version; run `findoc classify train`")
        # Wrapped model.
        return DocTypeModel(data["model"], data["meta"])


@lru_cache(maxsize=2)
def load_model(path: Path) -> DocTypeModel | None:
    # Load if the file exists, else None.
    return DocTypeModel.load(path) if path.is_file() else None


def _sample(args: tuple[str, int]) -> np.ndarray:
    # Render one page and compute its features (runs in a worker).
    return page_features(synthetic_page(*args))


def train(
    out: Path = Path("models/doctype.pkl"),
    per_class: int = 150,
    val_per_class: int = 50,
    workers: int = -1,
    seed: int = 0,
    log=print,  # noqa: ANN001
) -> DocTypeModel:
    # CPU count.
    import os

    # Parallel rendering.
    from concurrent.futures import ProcessPoolExecutor

    # Gradient-boosted trees.
    from sklearn.ensemble import HistGradientBoostingClassifier

    # Start timer.
    t0 = time.perf_counter()
    # Default workers.
    if workers < 0:
        workers = max(1, min(8, (os.cpu_count() or 2) - 1))

    # Render n pages per class and return features and labels.
    def make(base: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        # (class, seed) pairs.
        jobs = [(c, base + i) for c in CLASSES for i in range(n)]
        # Parallel...
        if workers > 1:
            with ProcessPoolExecutor(workers) as pool:
                x = list(pool.map(_sample, jobs, chunksize=4))
        # ...or serial.
        else:
            x = [_sample(j) for j in jobs]
        # Feature matrix and label vector.
        return np.stack(x), np.array([CLASSES.index(c) for c, _ in jobs])

    # Progress.
    log(f"Rendering {per_class} training pages per class ...")
    # Training data.
    x, y = make(seed * 1_000_000, per_class)
    # Classifier.
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
    # Train.
    clf.fit(x, y)
    # Progress.
    log(f"Validating on {val_per_class} other pages per class ...")
    # Validation data from different seeds.
    xv, yv = make(seed * 1_000_000 + 500_000, val_per_class)
    # Predictions.
    pred = clf.predict(xv)
    # Confusion table: true class -> predicted class -> count.
    confusion = {
        CLASSES[t]: {CLASSES[p]: int(((yv == t) & (pred == p)).sum()) for p in range(len(CLASSES))}
        for t in range(len(CLASSES))
    }
    # Training statistics.
    meta = {
        "per_class": per_class,
        "val_per_class": val_per_class,
        "accuracy": round(float((pred == yv).mean()), 4),
        "confusion": confusion,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    # Wrap.
    model = DocTypeModel(clf, meta)
    # Save.
    model.save(out)
    # Trained model.
    return model
