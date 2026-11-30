"""Phase 7 pipeline stage: invoice fields, line items and invoice checks (after OCR).

**Second look at GSTINs.** A GSTIN that fails its check character after the page-wide OCR is
read again from its own crop, enlarged, with only 0-9 and A-Z allowed (no detection step, so
nothing else on the line interferes). If that reading is a valid GSTIN close to the first
one, it replaces it: the first reading was an OCR error. A printed GSTIN that really is
invalid stays invalid however often it is read, so this does not hide the fraud.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Regular expressions.
import re

# String similarity.
from difflib import SequenceMatcher

# Cache the LayoutLMv3 model.
from functools import lru_cache

# Model folder.
from pathlib import Path

# OpenCV: enlarging crops for re-reading.
import cv2

# NumPy: image arrays.
import numpy as np

# Settings: which extractor, model folder.
from findoc.config import get_settings

# Invoice checks (maths, GST, totals).
from findoc.fraud.invoice_rules import run_invoice_rules

# GSTIN validation.
from findoc.recognize import gstin as gst

# Rule-based extractor and invoice record.
from findoc.recognize.invoice import Invoice, RuleExtractor, amount_in_words_text

# Shared types.
from findoc.types import BBox, DocType, Document, ExtractedField, OcrWord

# Words that suggest a tax invoice.
INVOICE_CUES = re.compile(r"tax\s*invoice|gstin|\bhsn\b|\bcgst\b|\bigst\b")


@lru_cache(maxsize=1)
# Load the LayoutLMv3 extractor once (needs transformers).
def _layout_extractor(path: Path):  # type: ignore[no-untyped-def]  # noqa: ANN202
    # Imported only when used (heavy dependency).
    from findoc.recognize.layout import LayoutExtractor

    return LayoutExtractor(path)


def looks_like_invoice(text: str) -> bool:
    """At least two invoice cues ("Tax Invoice", GSTIN, HSN, CGST, IGST) in the OCR text."""
    return len(set(INVOICE_CUES.findall(text.lower()))) >= 2


def extract_invoice(doc: Document) -> Invoice:
    # Settings.
    s = get_settings()
    # Use LayoutLMv3 if asked, or in "auto" mode when the trained model folder exists.
    use_layout = s.invoice_extractor == "layoutlmv3" or (
        s.invoice_extractor == "auto" and (s.invoice_model / "config.json").is_file()
    )
    # Try the learned extractor first.
    if use_layout:
        # The page image (LayoutLMv3 uses text, positions and the image).
        img = doc.enhanced if doc.enhanced is not None else doc.flat
        # Extract with LayoutLMv3...
        try:
            return _layout_extractor(s.invoice_model).extract(doc.words, img)
        except ImportError as exc:  # transformers not installed: say so and use the rules
            doc.messages.append(f"LayoutLMv3 unavailable ({exc}); rule-based extraction used")
    # ...or with the hand-written rules.
    return RuleExtractor().extract(doc.words)


# Fields holding GST numbers.
GSTIN_FIELDS = ("vendor_gstin", "buyer_gstin")
# Characters a GSTIN may contain.
ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _alnum(text: str) -> str:
    # Upper case, letters and digits only.
    return re.sub(r"[^0-9A-Z]", "", text.upper())


def word_containing(words: list[OcrWord], value: str) -> OcrWord | None:
    """The OCR word (line) the extracted value came from: exact containment first, else the
    most similar word (the extractor may have repaired a few characters)."""
    # Value to look for.
    target = _alnum(value)
    # Empty value.
    if not target:
        return None
    # Best similar word so far (needs at least 75% similarity).
    best, best_ratio = None, 0.75
    # Check each OCR word:
    for w in words:
        # its cleaned text.
        t = _alnum(w.text)
        # Contains the value exactly: done.
        if target in t:
            return w
        # Otherwise compare with the word's ending (the GSTIN usually ends the line).
        ratio = SequenceMatcher(None, target, t[-len(target) :]).ratio()
        # Keep the most similar.
        if ratio > best_ratio:
            best, best_ratio = w, ratio
    # Best match or None.
    return best


def reread_gstin(engine: object, img: np.ndarray, box: BBox, first: str) -> str | None:
    """Read the GSTIN in ``box`` again at 2x and 3x; return a valid GSTIN that differs from
    the first reading in at most 4 places, or None."""
    # Box height.
    h = box.y1 - box.y0
    # Expand the box 15% up and down, within the image.
    y0, y1 = int(max(0, box.y0 - 0.15 * h)), int(min(img.shape[0], box.y1 + 0.15 * h))
    # And 4 pixels left and right.
    x0, x1 = int(max(0, box.x0 - 4)), int(min(img.shape[1], box.x1 + 4))
    # The GSTIN area.
    crop = img[y0:y1, x0:x1]
    # Empty crop.
    if crop.size == 0:
        return None
    # The first reading, cleaned.
    first = gst.clean(_alnum(first))
    # Try enlarging 2x, then 3x (small text reads better larger).
    for scale in (2, 3):
        # Enlarged crop.
        big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        # Read it as one line of letters and digits.
        text, _ = engine.read_line(big, allowlist=ALNUM)  # type: ignore[attr-defined]
        # Clean.
        t = _alnum(text)
        # Too short to be a GSTIN.
        if len(t) < 15:
            continue
        # Validate the last 15 characters.
        valid, _ = gst.validate(t[-15:])
        # Accept only if valid and close to the first reading (not a different number).
        if valid and (
            len(first) != 15 or sum(a != b for a, b in zip(valid, first, strict=False)) <= 4
        ):
            return valid
    return None


def second_look_gstins(doc: Document, inv: Invoice) -> None:
    """Re-read each GSTIN that fails validation (see the module docstring)."""
    # GSTINs that failed validation.
    todo = [k for k in GSTIN_FIELDS if inv.fields.get(k) and not gst.validate(inv.fields[k])[0]]
    # Page image.
    img = doc.enhanced if doc.enhanced is not None else doc.flat
    # Nothing to fix.
    if not todo or img is None:
        return
    # Imported here to avoid a cycle.
    from findoc.recognize.ocr import OcrUnavailableError, load_engine

    # Need the OCR engine...
    try:
        engine, _ = load_engine()
    # ...if available.
    except OcrUnavailableError:
        return
    # For each invalid GSTIN:
    for k in todo:
        # find where it was read on the page,
        word = word_containing(doc.words, inv.fields[k])
        # (skip if not found)
        if word is None:
            continue
        # read that area again,
        new = reread_gstin(engine, img, word.bbox, inv.fields[k])
        # and if that gives a valid GSTIN, use it and say so.
        if new:
            doc.messages.append(f"{k}: '{inv.fields[k]}' re-read as {new} (valid)")
            inv.fields[k] = new


def invoice_stage(doc: Document) -> Document:
    # Not for cheques or pages without text.
    if doc.doc_type is DocType.CHEQUE or not doc.words:
        return doc
    # Type not decided by the classifier:
    if doc.doc_type is not DocType.INVOICE:
        # decide from the text.
        if not looks_like_invoice(doc.full_text):
            return doc
        doc.doc_type = DocType.INVOICE
    # Extract fields and line items.
    inv = extract_invoice(doc)
    # Re-read invalid GSTINs.
    second_look_gstins(doc, inv)
    # "Amount in words" line, if any.
    words_total = amount_in_words_text(doc.words)
    # Add it if the extractor missed it.
    if words_total and "amount_words" not in inv.fields:
        inv.fields["amount_words"] = words_total
    # Parsed, normalised values.
    norm = inv.normalized()
    # Average OCR confidence.
    conf = sum(w.confidence for w in doc.words) / len(doc.words)
    # Store each field.
    doc.fields = [
        ExtractedField(
            name=k,
            value=v,
            raw=v,
            normalized=norm["fields"].get(k),
            method=inv.method,
            confidence=round(conf, 4),
        )
        for k, v in inv.fields.items()
    ]
    # Store each line item with its row number.
    doc.line_items = [
        {"row": i + 1, **{k: v for k, v in it.items()}, "normalized": norm["items"][i]}
        for i, it in enumerate(inv.items)
    ]
    # Run invoice checks.
    checks = run_invoice_rules(norm)
    # Add them to the document.
    doc.checks.extend(checks)
    # Which ones flagged.
    fired = [c.id for c in checks if c.fired]
    # Summary.
    doc.messages.append(
        f"Invoice ({inv.method}): {len(inv.fields)} fields, {len(inv.items)} line items; "
        f"checks flagged {fired or 'nothing'}"
    )
    return doc
