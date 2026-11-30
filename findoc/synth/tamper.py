"""Synthetic digital forgeries of captured cheques, with exact masks (Phase 6).

The threat modelled here is the common one for remote cheque deposit: the fraudster edits the
**photo or video frame** before submitting it, e.g. changing the amount, payee or date. Three
standard manipulations from the image-forensics literature, each applied to a field region
given as a quadrilateral in *image* coordinates (where the field appears in the capture):

* ``retype`` (erase and rewrite): the ink in the field is removed by inpainting and new text
  is drawn digitally. The new pixels never went through the camera, so they lack its sensor
  noise and JPEG history.
* ``splice``: the same field is cut from **another** capture (a different cheque, different
  lighting, noise, blur and compression) and pasted in, resampled to fit.
* ``copymove``: a region of the **same** image (another written line) is copied, slightly
  rescaled and rotated, and pasted over the field. Same camera noise, but the resampling
  smooths it.

All edited images are then saved again as JPEG, as an edited upload would be. The returned mask
marks the pixels that were changed (before that final compression), which is the ground truth
for pixel-level evaluation.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# OpenCV: inpainting, warping, JPEG.
import cv2

# NumPy: arrays.
import numpy as np

# Three ways a forger edits a cheque: retype a field, paste from another cheque, copy within the
# same cheque.
KINDS = ("retype", "splice", "copymove")
INK = (110, 35, 20)  # BGR, the synthetic ballpoint colour


def _quad_mask(shape: tuple[int, int], quad: np.ndarray) -> np.ndarray:
    # Empty mask...
    m = np.zeros(shape, np.uint8)
    # ...filled inside the quad.
    cv2.fillConvexPoly(m, np.round(quad).astype(np.int32), 255)
    # 0/255 mask.
    return m


def _rect_to_quad(w: int, h: int, quad: np.ndarray) -> np.ndarray:
    # Rectangle corners.
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    # Homography rectangle -> quad.
    return cv2.getPerspectiveTransform(src, quad.astype(np.float32))


def _feather(mask: np.ndarray, px: float) -> np.ndarray:
    # Soft-edged 0..1 mask with a channel axis.
    return cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), px)[..., None]


def _text_patch(text: str, w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    """Dark-ink text on transparent background as an (h, w) alpha map, filling the box."""
    # Empty alpha map.
    alpha = np.zeros((h, w), np.uint8)
    # Handwriting-like font.
    font = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX
    # Start at scale 1...
    scale = 1.0
    (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
    # ...then scale to fill the box.
    scale = min(0.92 * w / max(tw, 1), 0.75 * h / max(th, 1))
    (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
    # Start position: slight left margin, vertically centred.
    org = (int(rng.uniform(0.02, 0.08) * w), int((h + th) / 2))
    # Draw the text into the alpha map.
    cv2.putText(alpha, text, org, font, scale, 255, max(1, int(round(scale * 2))), cv2.LINE_AA)
    # Text alpha.
    return alpha


def retype(
    img: np.ndarray, quad: np.ndarray, rng: np.random.Generator, text: str | None = None
) -> np.ndarray:
    """Erase the ink inside ``quad`` (inpainting) and write ``text`` over it."""
    # Image size.
    h, w = img.shape[:2]
    # The field area.
    region = _quad_mask((h, w), quad)
    # Grey image.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Paper brightness in the field.
    paper = np.median(gray[region > 0])
    # Existing ink: clearly darker than the paper.
    ink = ((gray < paper - 40) & (region > 0)).astype(np.uint8) * 255
    # Grow it slightly to cover stroke edges.
    ink = cv2.dilate(ink, np.ones((5, 5), np.uint8))
    # Erase the ink by filling from the surrounding paper.
    out = cv2.inpaint(img, ink, 5, cv2.INPAINT_TELEA)
    # Field width...
    bw = int(np.linalg.norm(quad[1] - quad[0]))
    # ...and height.
    bh = int(np.linalg.norm(quad[3] - quad[0]))
    # Default new amount, e.g. "45,300/-".
    if text is None:
        text = f"{int(rng.integers(10, 99))},{int(rng.integers(100, 999))}/-"
    # New text as alpha.
    alpha = _text_patch(text, max(bw, 8), max(bh, 8), rng)
    # Warp it into the field's perspective.
    alpha = cv2.warpPerspective(alpha, _rect_to_quad(bw, bh, quad), (w, h))
    # Soften slightly, 0..1.
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6).astype(np.float32)[..., None] / 255.0
    # Ballpoint colour, slightly varied.
    ink_colour = np.array(INK, np.float32) * rng.uniform(0.8, 1.1)
    # Write the new text.
    out = out.astype(np.float32) * (1 - alpha) + ink_colour * alpha
    # 8-bit.
    return np.clip(out, 0, 255).astype(np.uint8)


def paste(
    img: np.ndarray, quad: np.ndarray, source: np.ndarray, source_quad: np.ndarray
) -> np.ndarray:
    """Warp ``source_quad`` of ``source`` onto ``quad`` of ``img`` with a soft edge."""
    # Target size.
    h, w = img.shape[:2]
    # Source quad -> target quad.
    hmat = cv2.getPerspectiveTransform(source_quad.astype(np.float32), quad.astype(np.float32))
    # Source warped onto the target.
    warped = cv2.warpPerspective(source, hmat, (w, h), flags=cv2.INTER_LINEAR)
    # Soft-edged target mask.
    m = _feather(_quad_mask((h, w), quad), 1.5)
    # match the overall brightness of the target so the edit is not obvious to the eye
    # Hard mask for statistics.
    region = _quad_mask((h, w), quad) > 0
    # Per-channel brightness ratio target / source.
    gain = (img[region].astype(np.float32).mean(0) + 1) / (
        warped[region].astype(np.float32).mean(0) + 1
    )
    # Apply it.
    warped = np.clip(warped.astype(np.float32) * gain, 0, 255)
    # Blend in the pasted patch.
    out = img.astype(np.float32) * (1 - m) + warped * m
    # 8-bit.
    return np.clip(out, 0, 255).astype(np.uint8)


def copymove(
    img: np.ndarray, quad: np.ndarray, donor_quad: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Copy ``donor_quad`` of the same image onto ``quad``, slightly rescaled and rotated."""
    # Donor centre.
    c = donor_quad.mean(0)
    # Slight rescale.
    s = rng.uniform(0.85, 1.15)
    # Slight rotation.
    a = np.deg2rad(rng.uniform(-3, 3))
    # Rotation matrix.
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    # Rotated and scaled donor quad.
    donor = (donor_quad - c) @ rot.T * s + c
    # Paste from the same image.
    return paste(img, quad, img, donor)


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    # Encode as JPEG at the given quality...
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    # ...and decode: the image now carries that compression.
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


def changed_mask(before: np.ndarray, after: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Ground truth: pixels the edit changed, closed into regions, inside the field quad."""
    # Pixels that changed by more than 4 levels.
    diff = np.abs(before.astype(np.int16) - after.astype(np.int16)).max(axis=2) > 4
    # Close small gaps into regions.
    m = cv2.morphologyEx(diff.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    # The field area, slightly grown.
    region = cv2.dilate(_quad_mask(m.shape, quad), np.ones((5, 5), np.uint8))
    # Changed pixels inside the field.
    return (m > 0) & (region > 0)


def tamper(
    img: np.ndarray,
    quad: np.ndarray,
    kind: str,
    rng: np.random.Generator,
    donor_quad: np.ndarray | None = None,
    source: np.ndarray | None = None,
    source_quad: np.ndarray | None = None,
    quality: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one manipulation and re-save as JPEG. Returns (edited image, changed-pixel mask)."""
    # Retype.
    if kind == "retype":
        edited = retype(img, quad, rng)
    # Splice from another cheque (needs a source).
    elif kind == "splice":
        if source is None or source_quad is None:
            raise ValueError("splice needs a source image and quad")
        edited = paste(img, quad, source, source_quad)
    # Copy-move within the cheque (needs a donor area).
    elif kind == "copymove":
        if donor_quad is None:
            raise ValueError("copymove needs a donor quad")
        edited = copymove(img, quad, donor_quad, rng)
    # Unknown kind.
    else:
        raise ValueError(f"unknown tamper kind {kind!r}; expected one of {KINDS}")
    # Ground-truth edited pixels.
    mask = changed_mask(img, edited, quad)
    # Re-save as JPEG (as a forger's editor would) and return with the mask.
    return jpeg(edited, quality or int(rng.integers(85, 96))), mask


# ------------------------------------------------------------------------- training samples

# Fields a forger edits.
FIELDS = ("amount_figures", "payee", "date", "amount_words_1", "amount_words_2")
DONOR_BOX = (300, 200, 500, 268)  # part of the payee line: handwriting to copy from


def box_quad(box: tuple[int, int, int, int], page_to_image: np.ndarray) -> np.ndarray:
    """A template/page box -> its quadrilateral in the capture."""
    # Box in page pixels.
    x0, y0, x1, y1 = box
    # Its corners.
    pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    # Mapped into the photo.
    return cv2.perspectiveTransform(pts, page_to_image).reshape(-1, 2)


def capture(
    seed: int, bank: str | None = None, quality: int | None = None, blur: float = 0.0
) -> tuple[np.ndarray, object, np.ndarray]:
    """A synthetic cheque photo with a random camera JPEG quality (80-95).
    Returns (photo, cheque truth, page -> photo homography)."""
    # Imported here to avoid cycles.
    from findoc.synth.cheque import render_cheque
    from findoc.synth.dataset import CHEQUE_FILL, CHEQUE_PHOTO_SIZE
    from findoc.synth.photo import photograph

    # Seeded generator.
    rng = np.random.default_rng(seed)
    # Render a cheque.
    page, truth = render_cheque(rng, bank=bank)
    # Camera JPEG quality.
    q = quality or int(rng.integers(80, 96))
    # Photograph it.
    photo, quad = photograph(
        page, rng, size=CHEQUE_PHOTO_SIZE, fill=CHEQUE_FILL, blur_sigma=blur, jpeg_quality=q
    )
    # Page size.
    h, w = page.shape[:2]
    # Page corners.
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    # Photo, truth and page -> photo homography.
    return photo, truth, cv2.getPerspectiveTransform(src, quad.astype(np.float32))


def forged_sample(
    seed: int, forged: bool, kind: str | None = None, field: str | None = None
) -> dict:
    """One synthetic capture, clean or forged, with everything an evaluation needs:
    ``image``, ``mask`` (changed pixels), ``page`` (document pixels), ``page_to_image``,
    ``bank``, ``kind``, ``field``. Clean samples are sometimes re-saved as JPEG too, as an
    innocent re-upload would be, so "was re-compressed" alone is not evidence."""
    # Bank layouts.
    from findoc.synth.cheque import BANKS, field_specs

    # Generator for choices in this sample.
    rng = np.random.default_rng((seed, 7))
    # A clean capture.
    photo, truth, hmat = capture(seed)
    # Photo size.
    h, w = photo.shape[:2]
    # Which photo pixels are cheque.
    page = cv2.warpPerspective(np.ones((736, 1624), np.uint8), hmat, (w, h)) > 0
    # Common fields.
    out = {"page_to_image": hmat, "bank": truth.bank, "page": page, "kind": None, "field": None}
    # Clean sample:
    if not forged:
        # half are re-saved (innocent re-upload),
        if rng.random() < 0.5:
            photo = jpeg(photo, int(rng.integers(85, 96)))
        # no edited pixels.
        return out | {"image": photo, "mask": np.zeros((h, w), bool)}
    # Edit kind (cycled by seed unless given).
    kind = kind or KINDS[seed % len(KINDS)]
    # Field to edit.
    field = field or FIELDS[seed % len(FIELDS)]
    # Field boxes of this bank.
    specs = {f.name: f for f in field_specs(BANKS[truth.bank])}
    # Field area in the photo.
    quad = box_quad(specs[field].box, hmat)
    # Another cheque of the same bank (splice source).
    src, _, h2 = capture(seed + 77_777, bank=truth.bank, blur=float(rng.uniform(0, 1)))
    # Where to copy from for copy-move.
    donor = (170, 276, 700, 342) if field == "payee" else DONOR_BOX
    # Apply the edit.
    image, mask = tamper(
        photo,
        quad,
        kind,
        rng,
        donor_quad=box_quad(donor, hmat),
        source=src,
        source_quad=box_quad(specs[field].box, h2),
    )
    # Edited image, mask and labels.
    return out | {"image": image, "mask": mask, "kind": kind, "field": field}
