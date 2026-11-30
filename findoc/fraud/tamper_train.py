"""Train the tamper model on synthetic clean and forged cheques (``findoc tamper train``).

    findoc tamper train                     # ~3-5 min on a laptop CPU, writes models/tamper.pkl

Each training cheque is rendered, photographed (random camera JPEG quality 80-95) and either
left clean (half of those re-saved as JPEG, like an innocent re-upload) or forged with one of
the three manipulations of :mod:`findoc.synth.tamper` in a handwritten field, then re-saved.
Every 16x16 block on the page becomes one training example: its 35 forensic features
(:func:`findoc.fraud.tamper.block_features`) and whether the forger changed it.

Validation uses different seeds. Each validation cheque gets one score: the highest field
score (90th percentile of block probabilities inside each field box). The threshold is the
smallest value that keeps false alarms on clean validation cheques at or below
``target_fpr`` (never below 0.5); detection rate and AUC at that threshold are recorded in
the model file and printed.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# CPU count for parallel workers.
import os

# Training time.
import time

# Run sample generation in several processes.
from concurrent.futures import ProcessPoolExecutor

# Model output path.
from pathlib import Path

# OpenCV: warping and masks.
import cv2

# NumPy: arrays and statistics.
import numpy as np

# Feature extraction and the model wrapper.
from findoc.fraud.tamper import FIELD_WEIGHTS, TamperModel, block_features, blocks, upsample


def dewarp_sample(s: dict, size: tuple[int, int] = (1624, 736)) -> dict:
    """The same sample seen as a 2D-dewarped page (for the "detect on the flat page" baseline):
    image, mask and page warped by the true page -> image homography, inverted."""
    # Inverse of page -> image: image -> flat page.
    hinv = np.linalg.inv(s["page_to_image"])
    # Helper: warp an array to the flat page with a given interpolation.
    warp = lambda a, f: cv2.warpPerspective(a, hinv, size, flags=f)  # noqa: E731
    # Same sample, but flattened.
    return s | {
        "image": warp(s["image"], cv2.INTER_CUBIC),
        # Edited-pixel mask (nearest neighbour keeps it binary).
        "mask": warp(s["mask"].astype(np.uint8), cv2.INTER_NEAREST) > 0,
        # Every pixel of the flat page is page.
        "page": np.ones(size[::-1], bool),
        # Already flat: identity.
        "page_to_image": np.eye(3),
    }


def _sample_blocks(args: tuple[int, bool, str]) -> tuple[np.ndarray, np.ndarray]:
    # Imported inside so worker processes import it themselves.
    from findoc.synth.tamper import forged_sample

    # Which sample, edited or not, original or flat.
    seed, forged, view = args
    # Render a synthetic capture (forged or clean) with its true edit mask.
    s = forged_sample(seed, forged)
    # Baseline: flatten it first.
    if view == "flat":
        s = dewarp_sample(s)
    # 16x16 blocks that are almost fully on the page.
    pb = blocks(s["page"].astype(np.float32)) > 0.9
    # 35 features per block.
    feats = block_features(s["image"], s["page"])
    # Label: block is "edited" if more than 25% of it was edited.
    labels = blocks(s["mask"].astype(np.float32)) > 0.25
    # Features and labels of page blocks only.
    return feats[pb], labels[pb]


def field_quads(sample: dict) -> dict[str, np.ndarray]:
    # Bank layouts.
    from findoc.synth.cheque import BANKS, field_specs

    # Box -> quadrilateral in the image.
    from findoc.synth.tamper import box_quad

    # Where each weighted field (amount, payee, date...) lies in the capture.
    return {
        f.name: box_quad(f.box, sample["page_to_image"])
        for f in field_specs(BANKS[sample["bank"]])
        if f.name in FIELD_WEIGHTS
    }


def capture_score(model: TamperModel, sample: dict) -> tuple[float, str, float]:
    """(weighted top field score, its name, pixel AUC or nan) for one synthetic capture,
    scored directly in the capture (ground-truth field positions)."""
    # The capture.
    img = sample["image"]
    # Per-block edit probability, enlarged to pixel size.
    prob = upsample(model.block_probability(img, sample["page"]), img.shape[:2])
    # Best field score so far and its field.
    best, name = -1.0, ""
    # For each field:
    for fname, quad in field_quads(sample).items():
        # a mask of the field's area,
        m = np.zeros(img.shape[:2], np.uint8)
        # filled in;
        cv2.fillConvexPoly(m, np.round(quad).astype(np.int32), 1)
        # probabilities inside it.
        v = prob[m > 0]
        # Field score = 90th percentile (a small edit still counts) times the field's weight.
        if v.size:
            s = float(np.percentile(v, 90)) * FIELD_WEIGHTS[fname]
            # Keep the highest.
            if s > best:
                best, name = s, fname
    # Pixel AUC only for forged samples (clean ones have no edited pixels).
    auc = float("nan")
    # Edited pixels exist:
    if sample["mask"].any():
        # AUC function.
        from sklearn.metrics import roc_auc_score

        # Page pixels.
        page = sample["page"]
        # How well probabilities separate edited from clean pixels (every 7th pixel, for speed).
        auc = float(roc_auc_score(sample["mask"][page][::7], prob[page][::7]))
    # Score, top field, pixel AUC.
    return best, name, auc


def _validate(
    model_bytes: bytes, seed: int, forged: bool, view: str
) -> tuple[float, str, float, str]:
    # The model arrives as bytes from the parent process.
    import pickle

    # Sample generator.
    from findoc.synth.tamper import forged_sample

    model = pickle.loads(model_bytes)  # noqa: S301 - our own model, passed between processes
    # An unseen validation capture.
    s = forged_sample(seed, forged)
    # Flatten for the baseline.
    if view == "flat":
        s = dewarp_sample(s)
    # Score it.
    score, top, auc = capture_score(model, s)
    # Plus the field that was really edited (empty for clean).
    return score, top, auc, s["field"] or ""


def train(
    out: Path = Path("models/tamper.pkl"),
    samples: int = 80,
    val_samples: int = 40,
    seed: int = 0,
    workers: int = -1,
    target_fpr: float = 0.02,
    max_iter: int = 300,
    view: str = "original",
    log=print,  # noqa: ANN001
) -> TamperModel:
    """``view="flat"`` trains on 2D-dewarped pages instead (only for the Phase 6 experiment's
    baseline; the pipeline always uses a model trained on original captures)."""
    # Model serialisation.
    import pickle

    # Gradient-boosted decision trees.
    from sklearn.ensemble import HistGradientBoostingClassifier

    # AUC.
    from sklearn.metrics import roc_auc_score

    # Start the timer.
    t0 = time.perf_counter()
    # Default: all CPUs but one, at most 8.
    if workers < 0:
        workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    # One clean and one forged capture per training seed.
    jobs = [(seed * 100_000 + 10_000 + i, f, view) for i in range(samples) for f in (False, True)]
    # Progress message.
    log(f"Rendering {len(jobs)} training captures with {workers} workers ...")
    # Parallel: render and extract features in worker processes.
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_sample_blocks, jobs, chunksize=2))
    # Serial (one worker).
    else:
        parts = [_sample_blocks(j) for j in jobs]
    # All block features...
    x = np.concatenate([p[0] for p in parts])
    # ...and labels.
    y = np.concatenate([p[1] for p in parts])
    # Progress.
    log(f"{len(x):,} blocks, {y.mean():.1%} edited; fitting gradient-boosted trees ...")
    # Trees with balanced class weights (edited blocks are rare).
    clf = HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=31, class_weight="balanced",
        random_state=seed,
    )  # fmt: skip
    # Train.
    clf.fit(x, y)
    # Wrap it.
    model = TamperModel(clf)

    # Validate on captures the model never saw (different seeds).
    log(f"Validating on {2 * val_samples} unseen captures ...")
    # Clean and forged validation seeds.
    vjobs = [(seed * 100_000 + 50_000 + i, f) for i in range(val_samples) for f in (False, True)]
    # Pickle once to send to workers.
    blob = pickle.dumps(model)
    # Parallel validation.
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            res = list(
                pool.map(
                    _validate, [blob] * len(vjobs), *zip(*vjobs, strict=True), [view] * len(vjobs)
                )
            )
    # Serial validation.
    else:
        res = [_validate(blob, s, f, view) for s, f in vjobs]
    # Scores of clean captures...
    clean = np.array([r[0] for (_, f), r in zip(vjobs, res, strict=True) if not f])
    # ...and of forged ones.
    forged = np.array([r[0] for (_, f), r in zip(vjobs, res, strict=True) if f])
    # Did the top field match the really edited field?
    top_ok = [r[1] == r[3] for (_, f), r in zip(vjobs, res, strict=True) if f]
    # Pixel AUCs that could be computed.
    pixel_auc = [r[2] for r in res if np.isfinite(r[2])]
    k = int(np.floor(target_fpr * len(clean)))  # clean captures allowed above the threshold
    # Threshold just above the k-th highest clean score (at least 0.5).
    threshold = max(0.5, float(np.sort(clean)[::-1][k]) + 1e-3) if len(clean) else 0.9
    # Store it (capped at 0.99).
    model.threshold = round(min(threshold, 0.99), 3)
    # Training and validation statistics saved with the model.
    model.meta = {
        "view": view,
        "samples": samples,
        "val_samples": val_samples,
        "blocks": int(len(x)),
        "image_auc": round(
            float(roc_auc_score([0] * len(clean) + [1] * len(forged), [*clean, *forged])), 4
        ),  # fmt: skip
        "pixel_auc": round(float(np.mean(pixel_auc)), 4) if pixel_auc else None,
        "detection_rate": round(float((forged >= model.threshold).mean()), 4),
        "false_alarm_rate": round(float((clean >= model.threshold).mean()), 4),
        "top_field_correct": round(float(np.mean(top_ok)), 4),
        "threshold": model.threshold,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    # Write the model file.
    model.save(out)
    # Trained model.
    return model
