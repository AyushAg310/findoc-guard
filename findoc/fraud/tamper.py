"""Tamper detection on the original capture, mapped onto the flat page (Phase 6, SRS 10.3/10.5).

**Why on the original.** Forensic traces are tiny statistical regularities: the 8x8 block
quantisation left by JPEG compression, sensor noise, the exact pixel grid. Dewarping resamples
every pixel (interpolation between neighbours, a different scale in different places), which
smears exactly those traces. So detection runs on the **original, un-resampled** capture, and
the resulting heatmap (not the pixels) is carried to the flat page through the mapping that made
the flat page: the homography for a photo, the 3D correspondence map (Phase 5) for a video.
``experiments/phase6_tamper_eval.py`` measures how much this matters.

**What is measured, per 16x16 block** (``block_features``, 35 numbers):

* the **JPEG error curve**: re-compress the image at qualities 50, 55, ... 95 and record the
  log mean squared change of the block at each. A region compressed before at quality Q barely
  changes when compressed at Q again (a "JPEG ghost", Farid 2009); a region pasted in or drawn
  after the camera's compression has a different history, so its curve has a different shape;
* the same curve with its mean removed (shape only);
* texture energy (log mean squared Laplacian), brightness, fraction of dark (ink) pixels and
  high-pass noise energy: how much error a block *should* show depends on its content. A
  stroke of ink changes far more under compression than plain paper, edited or not;
* the error curve and noise **relative to the typical block of the same kind** (ink or paper)
  on this capture: every phone compresses and denoises differently, so "normal" is set per
  capture.

**Why learned.** A fixed rule on the error ("flag blocks with unusually high error") fires on
every line of handwriting, because ink compresses differently from paper; on clean synthetic
cheques it flagged a field on every one. Telling "unusual for this content" from "unusual"
needs a model of what each kind of content normally looks like. A gradient-boosted tree
classifier (``HistGradientBoostingClassifier``) learns it from synthetic clean and forged
cheques with exact masks (:mod:`findoc.synth.tamper`, ``findoc tamper train``, a few minutes on
a CPU). It outputs, per block, the probability that it was edited. Model files stay out of
git, like the Phase 4 weights.

Without a trained model, ``classical_heatmap`` (the JPEG-ghost anomaly against the page) is
still computed and saved for a reviewer to look at, but ``TAMPER_REGION`` does not fire on it.

**Where it matters.** For a cheque, the map is warped into the template frame (Phase 2) and
scored inside each field box (the 90th percentile of the block probabilities, so two edited
digits are enough). Amount, payee and date weigh fully; other fields less.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Model file.
import pickle

# Model wrapper.
from dataclasses import dataclass, field

# Cache the loaded model.
from functools import lru_cache

# Model path.
from pathlib import Path

# OpenCV: JPEG recompression, filters, warping.
import cv2

# NumPy: block statistics.
import numpy as np

BLOCK = 16  # analysis block: a multiple of the 8x8 JPEG grid
# Recompress at JPEG quality 50, 55, ..., 95 (10 levels).
QUALITIES = tuple(range(50, 100, 5))
# The 35 features, in order:
FEATURE_NAMES = (
    # 10: error after recompressing at each quality (the "JPEG error curve"),
    [f"log_err_q{q}" for q in QUALITIES]
    # 10: the curve's shape (each value minus the block's average),
    + [f"shape_q{q}" for q in QUALITIES]
    # 4: content (texture, brightness, ink share, noise),
    + ["texture", "brightness", "ink_fraction", "noise"]
    # 10: the curve relative to typical blocks of the same kind in this photo,
    + [f"rel_err_q{q}" for q in QUALITIES]
    # 1: noise relative to typical.
    + ["rel_noise"]
)
TAMPER_THRESHOLD = 0.9  # field score above which TAMPER_REGION fires (see the Phase 6 guide)
FIELD_WEIGHTS = {  # how much an edit in this field matters
    "amount_figures": 1.0,
    "amount_words_1": 1.0,
    "amount_words_2": 1.0,
    "payee": 1.0,
    "date": 1.0,
    "signature": 0.8,
    "account_number": 0.7,
    "ifsc": 0.6,
    "micr": 0.6,
}
# Bumped when features change.
MODEL_VERSION = 2


def blocks(a: np.ndarray, b: int = BLOCK) -> np.ndarray:
    """Mean over non-overlapping b x b blocks (the image is cropped to a multiple of b)."""
    # Image size.
    h, w = a.shape[:2]
    # Number of whole blocks.
    hb, wb = h // b, w // b
    # Crop, reshape into blocks, and average inside each.
    return a[: hb * b, : wb * b].reshape(hb, b, wb, b, *a.shape[2:]).mean((1, 3))


def block_features(img: np.ndarray, page: np.ndarray | None = None) -> np.ndarray:
    """(H/16, W/16, 35) forensic features of every block (see the module docstring).

    ``page`` (bool, image size): the document region; the last 11 features compare each block
    with the typical block *of the same kind on this capture* (ink or paper), because what is
    normal depends on the phone's own compression and noise."""
    # Float copy.
    x = img.astype(np.float32)
    # Grey version.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Error per quality.
    err = []
    # For each JPEG quality:
    for q in QUALITIES:
        # recompress,
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        # decode,
        rec = cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32) if ok else x
        # and measure the mean squared change per block. Areas with a different compression history
        # react differently.
        err.append(blocks(((x - rec) ** 2).mean(axis=2)))
    # Stack the 10 errors per block, on a log scale.
    log_err = np.log(np.stack(err, axis=-1) + 1e-3)
    # Edge energy (Laplacian) per block: busy text vs smooth paper.
    texture = np.log(blocks(cv2.Laplacian(gray, cv2.CV_32F) ** 2) + 1)
    # Mean brightness.
    brightness = blocks(gray) / 255
    # Share of ink pixels.
    ink = blocks((gray < np.median(gray) - 40).astype(np.float32))
    # Fine noise: difference from a slightly blurred copy.
    noise = np.log(blocks((gray - cv2.GaussianBlur(gray, (0, 0), 1.0)) ** 2) + 1e-3)
    # Blocks on the page.
    pb = np.ones(ink.shape, bool) if page is None else blocks(page.astype(np.float32)) > 0.9
    # Relative curves (filled below).
    rel_err = np.zeros_like(log_err)
    # Relative noise.
    rel_noise = np.zeros_like(noise)
    # Compare ink blocks with ink blocks and paper blocks with paper blocks.
    for cls in (ink > 0.05, ink <= 0.05):  # ink blocks vs paper blocks
        # Reference blocks of this kind on the page.
        ref = pb & cls
        # Enough to take a median:
        if ref.sum() >= 5:
            # how far each block's curve is from the typical one,
            rel_err[cls] = log_err[cls] - np.median(log_err[ref], axis=0)
            # and its noise from the typical noise.
            rel_noise[cls] = noise[cls] - np.median(noise[ref])
    # Join all 35 features per block.
    return np.concatenate(
        [
            log_err,
            log_err - log_err.mean(axis=-1, keepdims=True),
            texture[..., None],
            brightness[..., None],
            ink[..., None],
            noise[..., None],
            rel_err,
            rel_noise[..., None],
        ],
        axis=-1,
    ).astype(np.float32)


# The trained classifier plus its threshold and metadata.
@dataclass
class TamperModel:
    classifier: object  # sklearn HistGradientBoostingClassifier
    threshold: float = TAMPER_THRESHOLD
    meta: dict = field(default_factory=dict)  # training record: samples, scores, time

    def block_probability(self, img: np.ndarray, page: np.ndarray) -> np.ndarray:
        """P(edited) per block (block grid); 0 outside ``page``."""
        # Features of every block.
        feats = block_features(img, page)
        # Page blocks.
        pb = blocks(page.astype(np.float32)) > 0.9
        # Probabilities (0 off the page).
        prob = np.zeros(pb.shape, np.float32)
        # Predict "edited" probability for page blocks.
        if pb.any():
            prob[pb] = self.classifier.predict_proba(feats[pb])[:, 1]
        # Per-block probabilities.
        return prob

    def save(self, path: Path) -> Path:
        # Create the folder.
        path.parent.mkdir(parents=True, exist_ok=True)
        # Everything needed to reload and check the model.
        data = {"version": MODEL_VERSION, "features": FEATURE_NAMES, "model": self.classifier,
                "threshold": self.threshold, "meta": self.meta}  # fmt: skip
        # Save.
        path.write_bytes(pickle.dumps(data))
        # Path written.
        return path

    @staticmethod
    def load(path: Path) -> TamperModel:
        # pickle runs code when loading: only ever load a model file you trained yourself
        data = pickle.loads(path.read_bytes())  # noqa: S301
        # Refuse models built for other features.
        if data.get("version") != MODEL_VERSION or list(data.get("features", [])) != list(
            FEATURE_NAMES
        ):
            raise ValueError(f"{path} was trained by another version; run `findoc tamper train`")
        # Wrapped model.
        return TamperModel(data["model"], data.get("threshold", TAMPER_THRESHOLD), data["meta"])


@lru_cache(maxsize=2)
def load_model(path: Path) -> TamperModel | None:
    # Load if the file exists.
    return TamperModel.load(path) if path.is_file() else None


def classical_heatmap(img: np.ndarray, page: np.ndarray) -> np.ndarray:
    """Untrained fallback / baseline (block grid, [0, 1]): JPEG-ghost anomaly, i.e. how far the
    block's worst error ratio (error / page median error, max over qualities) lies above the
    page's typical value, in robust standard deviations (3 -> 0, 12 -> 1)."""
    # Features.
    feats = block_features(img)
    # Back from log scale to errors.
    err = np.exp(feats[..., : len(QUALITIES)])
    # Page blocks.
    pb = blocks(page.astype(np.float32)) > 0.9
    # Too little page: no heat.
    if pb.sum() < 10:
        return np.zeros(pb.shape, np.float32)
    # Each block's worst error ratio vs the page median.
    ratio = (err / (np.median(err[pb], axis=0) + 1e-6)).max(axis=-1)
    # Typical ratio.
    med = float(np.median(ratio[pb]))
    # Robust spread (median absolute deviation scaled to a standard deviation).
    mad = 1.4826 * float(np.median(np.abs(ratio[pb] - med))) + 1e-6
    # 3 spreads above typical -> 0, 12 -> 1.
    heat = np.clip(((ratio - med) / mad - 3.0) / 9.0, 0, 1).astype(np.float32)
    # Nothing off the page.
    heat[~pb] = 0
    # Heatmap.
    return heat


def upsample(grid: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Block grid -> full image resolution (block centres interpolated linearly)."""
    # Target size.
    h, w = shape
    # Enlarge blocks to pixels with smooth interpolation.
    full = cv2.resize(
        grid, (grid.shape[1] * BLOCK, grid.shape[0] * BLOCK), interpolation=cv2.INTER_LINEAR
    )
    # Pad the leftover edge pixels.
    return cv2.copyMakeBorder(
        full, 0, h - full.shape[0], 0, w - full.shape[1], cv2.BORDER_REPLICATE
    ).astype(np.float32)


def page_mask(shape: tuple[int, int], corners: np.ndarray, shrink: float = 0.01) -> np.ndarray:
    """The page region in the original image (slightly inside the outline, off the paper edge)."""
    # Corners' centre.
    c = corners.mean(axis=0)
    # Shrink 1% towards the centre (stay off the paper edge).
    quad = c + (corners - c) * (1 - shrink)
    # Mask...
    m = np.zeros(shape, np.uint8)
    # ...filled inside.
    cv2.fillConvexPoly(m, np.round(quad).astype(np.int32), 1)
    # As booleans.
    return m.astype(bool)


def to_flat(
    heat: np.ndarray,
    flat_shape: tuple[int, int],
    homography: np.ndarray | list | None = None,
    flat_map: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Carry a full-resolution map from the original image to the flat page: through the 3D
    correspondence map (``flat_map[0][y, x], flat_map[1][y, x]`` = where flat pixel (x, y) came
    from) when there is one, otherwise through the original -> flat homography."""
    # Flat page size.
    fh, fw = flat_shape
    # 3D: use the per-pixel map.
    if flat_map is not None:
        # Where each flat pixel came from.
        mx, my = flat_map
        # Sample the heat there.
        return cv2.remap(heat, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)
    # Need one of the two.
    if homography is None:
        raise ValueError("need a homography or a flat map")
    # 2D: photo -> flat homography.
    hmat = np.asarray(homography, np.float64)
    # Warp the heat.
    return cv2.warpPerspective(heat, hmat, (fw, fh), flags=cv2.INTER_LINEAR)


def field_scores(
    heat_template: np.ndarray, boxes: dict[str, tuple[int, int, int, int]]
) -> dict[str, float]:
    """Score per field box: 90th percentile of the heat inside it (robust to a stray hot pixel,
    sensitive to a small edited area such as two changed digits)."""
    # Field -> score.
    out = {}
    # For each field box:
    for name, (x0, y0, x1, y1) in boxes.items():
        # heat inside it,
        v = heat_template[max(0, y0) : y1, max(0, x0) : x1]
        # 90th percentile.
        if v.size:
            out[name] = float(np.percentile(v, 90))
    # Scores.
    return out
