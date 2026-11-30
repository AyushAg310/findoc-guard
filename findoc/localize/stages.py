"""Phase 2 pipeline stages: template identification/registration and field reading."""

# Postpone evaluation of type hints.
from __future__ import annotations

# partial fixes the use_ocr argument of fields_stage.
from functools import partial

# NumPy: homography maths.
import numpy as np

# Settings: templates folder, keypoint method.
from findoc.config import get_settings

# Template matching (SIFT + RANSAC) and warping into the template frame.
from findoc.localize.align import identify, register, resize_to_width

# The built-in and custom bank templates.
from findoc.localize.templates import default_store

# Reads each field (payee, amount...) from its box.
from findoc.recognize.fields import read_cheque_fields

# OCR engine loading.
from findoc.recognize.ocr import OcrUnavailableError, load_engine, note_engine_load

# Document object and document types.
from findoc.types import DocType, Document

AMBIGUOUS_MARGIN = 1.3  # best template must beat the runner-up by 30% to be unambiguous


def align_stage(doc: Document) -> Document:
    """Is this a known cheque leaf? If so, warp it into the template's coordinate frame."""
    # Prefer the lighting-corrected page.
    img = doc.enhanced if doc.enhanced is not None else doc.flat
    # Skip if there is no page, or the classifier already said invoice/receipt.
    if img is None or doc.doc_type in (DocType.INVOICE, DocType.RECEIPT):  # classified (Phase 7)
        return doc
    # Current settings.
    s = get_settings()
    # All known cheque templates.
    store = default_store(s.templates_dir)
    # Templates share one width; scale the page to it so features match in size.
    width = next(iter(store)).size[0]
    scaled, scale = resize_to_width(img, width)

    # Find the best-matching template (most RANSAC inliers), or None.
    result = identify(scaled, store, method=s.feature_method)
    # No bank matched: treat as a general document.
    if result is None:
        doc.messages.append("No cheque template matched; treated as a general document.")
        return doc

    # The matched template.
    template = store.get(result.template_id)
    # It is a cheque of a known bank.
    doc.doc_type = DocType.CHEQUE
    doc.template_id = template.id
    # flat-page pixels -> template pixels = (scaled -> template) @ (flat -> scaled)
    doc.template_homography = (result.homography @ scale).round(8).tolist()
    # Warp the page into the template's frame so field boxes line up.
    doc.registered = register(scaled, result.homography, template)

    # Second-best template's inlier count.
    runner_up = sorted(result.scores.values(), reverse=True)[1] if len(result.scores) > 1 else 0
    # How clearly the best template beat the runner-up.
    margin = result.inliers / max(runner_up, 1)
    # Save match statistics.
    doc.quality.update(
        {
            "template_inliers": result.inliers,
            "template_inlier_ratio": round(result.inlier_ratio, 4),
            "template_margin": round(margin, 2),
        }
    )
    # Tell the user which bank was found.
    doc.messages.append(
        f"Cheque template: {template.name} ({result.inliers} inliers, {margin:.1f}x runner-up)"
    )
    # Too close to call: ask a person to confirm the bank.
    if margin < AMBIGUOUS_MARGIN:
        doc.messages.append("Template match is ambiguous; please confirm the bank.")
    return doc


def fields_stage(doc: Document, use_ocr: bool = True) -> Document:
    """Read every field of a registered cheque."""
    # Needs a registered cheque.
    if doc.registered is None or doc.template_id is None:
        return doc
    # The matched template (field boxes and rules).
    template = default_store(get_settings().templates_dir).get(doc.template_id)
    # OCR engine, if it can be loaded.
    engine = None
    # Tests can switch OCR off.
    if use_ocr:
        try:
            # Load (or reuse) the OCR engine and note how long it took.
            engine, load_ms = load_engine()
            note_engine_load(doc, engine, load_ms)
        # OCR not installed: carry on without reading text.
        except OcrUnavailableError as exc:
            doc.messages.append(f"Field OCR skipped: {exc}")
    # Crop each field box, clean it, read and parse it.
    doc.fields = read_cheque_fields(doc.registered, template, engine)
    # 1.0 if real OCR was used.
    doc.quality["fields_read_with_ocr"] = float(engine is not None)
    return doc


# Build a fields stage with OCR on or off.
def make_fields_stage(use_ocr: bool) -> partial[Document]:
    return partial(fields_stage, use_ocr=use_ocr)


def registered_box_to_flat(doc: Document, box: tuple[int, int, int, int]) -> np.ndarray:
    """Map a template box to the flat page (for drawing fields on the user's image)."""
    # Imported here because only this helper needs it.
    import cv2

    # Only valid after template registration.
    assert doc.template_homography is not None
    # Inverse homography: template -> flat page.
    inv = np.linalg.inv(np.array(doc.template_homography))
    # Box corners in template pixels.
    x0, y0, x1, y1 = box
    # Four corners, shaped for OpenCV.
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32).reshape(-1, 1, 2)
    # Map them onto the flat page.
    return cv2.perspectiveTransform(pts, inv).reshape(-1, 2)
