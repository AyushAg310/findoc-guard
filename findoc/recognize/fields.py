"""Cheque field extraction with template subtraction (FR-EXT-03..08).

After registration, the photo and the blank template reference are pixel-aligned. Everything
pre-printed (labels, lines, boxes, the security pattern) appears in both; everything written
or printed per-cheque appears only in the photo. So:

    ink = pixels where the photo is clearly darker than the (slightly thickened) reference

**Template subtraction** gives each field crop as clean dark ink on white, with the guide
lines and background pattern gone. That helps OCR a lot on handwriting.

The reference is first darkened with a small **erosion** (minimum filter): its lines become a
little thicker, so a 1-2 px registration error doesn't leave thin "edge" ghosts of the
template lines in the difference.

Each field crop is then read with ``OcrEngine.read_line`` (recognition only, no text
detection, because we already know where the text is) and parsed into a validated value.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Crop record.
from dataclasses import dataclass

# OpenCV: image operations.
import cv2

# NumPy: arrays.
import numpy as np

# Template type.
from findoc.localize.templates import ChequeTemplate

# Lighting correction.
from findoc.preprocess.illumination import normalize_illumination

# Parsers that turn OCR text into validated values.
from findoc.recognize.parsers import (
    normalize_account,
    normalize_ifsc,
    parse_amount_figures,
    parse_cheque_date,
    parse_micr,
    words_to_amount,
)

# Field description type.
from findoc.synth.cheque import FieldSpec

# Box and field records.
from findoc.types import BBox, ExtractedField

INK_DELTA = 45  # grey levels darker than the reference to count as ink
SIGNATURE_MIN_INK = 0.006  # fraction of the signature box that must be ink
OCR_HEIGHT = 64  # crops are scaled to this height for recognition


# One field's cleaned crop.
@dataclass
class FieldCrop:
    # Field name.
    name: str
    image: np.ndarray  # BGR crop, ink on white
    # Share of the box covered by ink.
    ink_ratio: float


def ink_mask(registered: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """255 where the registered photo has ink that the blank template doesn't."""
    # Photo, lighting-corrected, grey.
    reg = cv2.cvtColor(normalize_illumination(registered), cv2.COLOR_BGR2GRAY)
    # Blank cheque, same treatment.
    ref = cv2.cvtColor(normalize_illumination(reference), cv2.COLOR_BGR2GRAY)
    ref = cv2.erode(ref, np.ones((5, 5), np.uint8))  # thicken template strokes
    # How much darker the photo is than the blank cheque.
    diff = ref.astype(np.int16) - reg.astype(np.int16)
    # Ink = clearly darker than the blank cheque (printed lines cancel out).
    mask = (diff > INK_DELTA).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # drop speckle


def crop_fields(registered: np.ndarray, template: ChequeTemplate) -> dict[str, FieldCrop]:
    # Handwriting mask over the whole cheque.
    mask = ink_mask(registered, template.reference)
    # Field name -> crop.
    crops: dict[str, FieldCrop] = {}
    # For each field box:
    for spec in template.fields:
        # its corners,
        x0, y0, x1, y1 = spec.box
        # the ink inside it,
        m = mask[y0:y1, x0:x1]
        # the photo inside it.
        patch = registered[y0:y1, x0:x1]
        # White canvas...
        clean = np.full_like(patch, 255)
        # ...with only the ink pixels copied in (printed background removed).
        clean[m > 0] = patch[m > 0]
        # Store with its ink ratio.
        crops[spec.name] = FieldCrop(spec.name, clean, float(np.mean(m > 0)))
    # All crops.
    return crops


def compact_cells(crop: np.ndarray, cells: int, gap_ratio: float = 0.15) -> np.ndarray:
    """Re-space a boxed field (one character per cell) like ordinary text.

    Date boxes put each digit in its own box, so after template subtraction the digits sit far
    apart. OCR models trained on normal text then drop or merge characters. Cutting the crop
    into its cells, trimming each character and joining them with a normal letter gap turns
    "1   8   0   9 ..." into "18092026". Empty cells are skipped.
    """
    # Crop size.
    h, w = crop.shape[:2]
    # White gap of a normal letter spacing.
    gap = np.full((h, max(2, round(h * gap_ratio)), 3), 255, np.uint8)
    # Pieces to join.
    parts: list[np.ndarray] = []
    # For each cell:
    for i in range(cells):
        # cut it out,
        cell = crop[:, round(i * w / cells) : round((i + 1) * w / cells)]
        # find columns with ink,
        xs = np.where((cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY) < 200).any(axis=0))[0]
        # skip if empty,
        if len(xs) == 0:
            continue
        # add a gap before all but the first,
        if parts:
            parts.append(gap)
        # add the trimmed character.
        parts.append(cell[:, max(0, xs.min() - 2) : xs.max() + 3])
    # Joined image (or the original if all empty).
    return np.hstack(parts) if parts else crop


def _prepare(crop: np.ndarray, cells: int = 1) -> np.ndarray:
    """Trim empty margins and scale to a height the recogniser expects."""
    # Boxed field: re-space it first.
    if cells > 1:
        crop = compact_cells(crop, cells)
    # Grey.
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Ink pixel positions.
    ys, xs = np.where(gray < 200)
    # Crop to the ink with a 6-pixel margin.
    if len(xs):
        pad = 6
        crop = crop[
            max(0, ys.min() - pad) : ys.max() + pad, max(0, xs.min() - pad) : xs.max() + pad
        ]
    # Size.
    h, w = crop.shape[:2]
    # Scale to OCR_HEIGHT.
    scale = OCR_HEIGHT / max(h, 1)
    # Resized crop.
    return cv2.resize(crop, (max(1, round(w * scale)), OCR_HEIGHT), interpolation=cv2.INTER_CUBIC)


def _bbox(box: tuple[int, int, int, int]) -> BBox:
    # Tuple -> BBox.
    return BBox(x0=box[0], y0=box[1], x1=box[2], y1=box[3])


def per_cell_images(crop: np.ndarray, cells: int, pad: int = 10) -> list[np.ndarray]:
    """Each non-empty cell's character, trimmed and padded on white (one image per digit)."""
    # Crop size.
    h, w = crop.shape[:2]
    # One image per character.
    out = []
    # For each cell:
    for i in range(cells):
        # cut it out,
        cell = crop[:, round(i * w / cells) : round((i + 1) * w / cells)]
        # grey,
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
        # ink positions,
        ys, xs = np.where(gray < 200)
        # skip empty,
        if len(xs) == 0:
            continue
        # crop to the character,
        glyph = cell[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        # pad with white.
        out.append(cv2.copyMakeBorder(glyph, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                                      value=(255, 255, 255)))  # fmt: skip
    # Character images.
    return out


# How to tell a plausible reading of a boxed field from a garbled one.
# A date reading is plausible only if it parses as a real date.
BOXED_VALIDATORS = {"date": lambda text: parse_cheque_date(text) is not None}


def read_boxed(engine: object, spec: FieldSpec, crop: np.ndarray) -> tuple[str, float, str]:
    """Read a boxed field (one character per cell) with validated fallbacks.

    Tries, in order of measured reliability, and keeps the first reading that validates:

    1. ``spaced``: the crop as written (digits far apart);
    2. ``compact``: cells re-joined with normal letter spacing (:func:`compact_cells`);
    3. ``per_cell``: each character recognised on its own, then concatenated.

    Returns (text, confidence, variant). If nothing validates, the ``spaced`` reading is
    returned so the rule reports the field as unreadable.
    """
    # Validator for this field (default: non-empty).
    validate = BOXED_VALIDATORS.get(spec.name, lambda text: bool(text))
    # First reading, used if nothing validates.
    first: tuple[str, float, str] | None = None
    # Try "spaced" then "compact".
    for variant in ("spaced", "compact"):
        # Prepare the crop.
        img = _prepare(crop, spec.cells if variant == "compact" else 1)
        # Read it.
        text, conf = _read(engine, spec, img)
        # Trim.
        text = text.strip()
        # Remember the first reading.
        first = first or (text, conf, variant)
        # Valid: done.
        if validate(text):
            return text, conf, variant
    # Last resort: read each character separately.
    chars, confs = [], []
    # For each character image:
    for glyph in per_cell_images(crop, spec.cells):
        # read it,
        text, conf = _read(engine, spec, _prepare(glyph))
        # keep one character,
        chars.append(text.strip()[:1])
        # and its confidence.
        confs.append(conf)
    # Join.
    text = "".join(chars)
    # Valid: use it.
    if validate(text):
        return text, min(confs, default=0.0), "per_cell"
    # Always set by the loop above.
    assert first is not None
    # Nothing validated: return the first reading.
    return first


def _read(engine: object, spec: FieldSpec, img: np.ndarray) -> tuple[str, float]:
    """Call the engine. Simulation/test engines may implement ``read_field`` to know which
    field they are reading; real engines only see the image."""
    # Does the engine want the field name (simulated OCR)?
    read_field = getattr(engine, "read_field", None)
    # Yes: pass it.
    if read_field is not None:
        return read_field(spec.name, img, spec.allowlist)
    # Real OCR: just the image and allowed characters.
    return engine.read_line(img, allowlist=spec.allowlist)  # type: ignore[attr-defined]


def read_cheque_fields(
    registered: np.ndarray, template: ChequeTemplate, engine: object | None
) -> list[ExtractedField]:
    """Extract and normalise every field. ``engine`` None = no OCR (signature only)."""
    # Clean crops of every field.
    crops = crop_fields(registered, template)
    # Field -> (text, confidence).
    raw: dict[str, tuple[str, float]] = {}
    # Field -> which reading variant worked.
    variants: dict[str, str] = {}
    # With OCR:
    if engine is not None:
        # for each field,
        for spec in template.fields:
            # (signatures are not read as text)
            if spec.kind == "signature":
                continue
            # its crop,
            crop = crops[spec.name]
            # empty box: no text.
            if crop.ink_ratio < 0.001:  # nothing written there
                raw[spec.name] = ("", 0.0)
                continue
            # Boxed field (date).
            if spec.cells > 1:
                # Read with fallbacks.
                text, conf, variant = read_boxed(engine, spec, crop.image)
                # Note which worked.
                variants[spec.name] = variant
            # Ordinary field:
            else:
                text, conf = _read(engine, spec, _prepare(crop.image))
            # Store the reading.
            raw[spec.name] = (text.strip(), conf)

    # Extracted fields.
    out: list[ExtractedField] = []

    # Helper to append one field record.
    def add(name: str, value: str, normalized: str | None, conf: float, box_of: str) -> None:
        out.append(
            ExtractedField(
                name=name,
                value=value,
                raw=value,
                normalized=normalized,
                method=variants.get(box_of),
                confidence=round(conf, 4),
                bbox=_bbox(template.field(box_of).box),
            )
        )

    # Parse each field with its own parser:
    if engine is not None:
        # Date -> ISO date if valid.
        text, conf = raw.get("date", ("", 0.0))
        d = parse_cheque_date(text)
        add("date", text, d.isoformat() if d else None, conf, "date")

        # Payee as read.
        text, conf = raw.get("payee", ("", 0.0))
        add("payee", text, text or None, conf, "payee")

        # Amount in words, line 1...
        w1, c1 = raw.get("amount_words_1", ("", 0.0))
        # ...and line 2,
        w2, c2 = raw.get("amount_words_2", ("", 0.0))
        # joined.
        words = f"{w1} {w2}".strip()
        # Words -> number ("Twelve thousand..." -> 12000).
        parsed = words_to_amount(words)
        # Confidence: OCR confidence times parsing confidence.
        conf = min(c for c in (c1, c2 or c1) if c is not None) * parsed.confidence
        # Number as text.
        normalized = str(parsed.value) if parsed.value is not None else None
        # Store.
        add("amount_words", words, normalized, conf, "amount_words_1")

        # Amount in figures.
        text, conf = raw.get("amount_figures", ("", 0.0))
        # Parse "12,000/-".
        fig = parse_amount_figures(text)
        # Store.
        add("amount_figures", text, str(fig) if fig is not None else None, conf, "amount_figures")

        # Account number (9-18 digits).
        text, conf = raw.get("account_number", ("", 0.0))
        add("account_number", text, normalize_account(text), conf, "account_number")

        # IFSC code.
        text, conf = raw.get("ifsc", ("", 0.0))
        add("ifsc", text, normalize_ifsc(text), conf, "ifsc")

        # MICR line.
        text, conf = raw.get("micr", ("", 0.0))
        # Parse its parts.
        micr = parse_micr(text)
        # Store.
        add("micr", text, str(micr) if micr else None, conf, "micr")

    # Ink in the signature box.
    sig = crops["signature"].ink_ratio
    # Signed if enough ink.
    present = sig >= SIGNATURE_MIN_INK
    # Store presence with a confidence that grows with distance from the threshold.
    add(
        "signature",
        "present" if present else "absent",
        f"{sig:.4f}",
        min(1.0, sig / (2 * SIGNATURE_MIN_INK)) if present else 1.0 - sig / SIGNATURE_MIN_INK,
        "signature",
    )
    # All fields.
    return out
