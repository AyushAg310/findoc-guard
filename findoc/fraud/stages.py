"""Fraud pipeline stages: validation rules (Phase 2) and the risk score (Phase 6)."""

# Postpone evaluation of type hints.
from __future__ import annotations

# OpenCV: warping the heatmap into the template.
import cv2

# NumPy: arrays.
import numpy as np

# Settings.
from findoc.config import get_settings

# Duplicate search.
from findoc.fraud.duplicates import DuplicateIndex, Match, ink_image

# Risk score.
from findoc.fraud.risk import risk_score

# Cheque rules.
from findoc.fraud.rules import run_cheque_rules

# Signature comparison.
from findoc.fraud.signature import SIGNATURE_THRESHOLD, SignatureStore, signature_image

# Tamper detection helpers.
from findoc.fraud.tamper import (
    FIELD_WEIGHTS,
    classical_heatmap,
    field_scores,
    load_model,
    page_mask,
    to_flat,
    upsample,
)

# Shared types.
from findoc.types import CheckResult, DocType, Document, InputKind


def rules_stage(doc: Document) -> Document:
    # Cheques with read fields only.
    if doc.doc_type is not DocType.CHEQUE or not doc.fields:
        return doc
    # Were the fields read with real OCR?
    text_read = bool(doc.quality.get("fields_read_with_ocr"))
    # Run the rules and add the results.
    doc.checks.extend(run_cheque_rules(doc.fields, text_read=text_read))
    # Which flagged.
    fired = [c.id for c in doc.checks if c.fired]
    # Summary.
    doc.messages.append(f"Rule checks: {len(doc.checks)} run, {len(fired)} flagged {fired or ''}")
    return doc


def risk_stage(doc: Document) -> Document:
    """Combine every check that ran into one explainable score (last fraud stage)."""
    # No fields were read (no bank template matched, not a readable invoice): the content was
    # never checked, so a score of 0 would wrongly read as "safe". Flag it for a person instead.
    if not doc.fields and doc.flat is not None:
        doc.checks.append(
            CheckResult(
                id="NOT_VERIFIED",
                fired=True,
                severity=1.0,
                confidence=1.0,
                reason="Nothing on the page could be read and checked (bank not recognised, or "
                "not a readable cheque or invoice). A person must review it.",
            )
        )
    # Nothing ran: no score.
    if not doc.checks:
        return doc
    # Settings: bands and point overrides.
    s = get_settings()
    # Compute the score.
    risk = risk_score(doc.checks, s.risk_medium, s.risk_high, s.risk_points)
    # Store the number...
    doc.risk_score = risk.score
    # ...and the full breakdown.
    doc.risk = risk.as_dict()
    # Top three contributions for the message.
    top = ", ".join(f"{c['check']} +{c['contribution']:g}" for c in risk.contributions[:3])
    # Note if a critical finding forced High.
    forced = f"; forced high by {risk.forced_by}" if risk.forced_by else ""
    # Summary.
    doc.messages.append(f"Risk {risk.score}/100 ({risk.band}){': ' + top if top else ''}{forced}")
    return doc


def tamper_stage(doc: Document) -> Document:
    """Tamper heatmap on the original capture, carried to the flat page and the cheque fields.

    Sets ``doc.tamper_map`` (flat-page resolution, [0, 1]) and adds a ``TAMPER_REGION`` check.
    With a trained model (``findoc tamper train``) the map is the per-block probability of an
    edit; without one it is the classical JPEG-ghost anomaly, saved for review but not flagged.
    """
    # Settings.
    s = get_settings()
    # Switched off.
    if s.tamper == "off":
        return doc
    # Needs the original capture, corners and flat page.
    if doc.original is None or doc.corners is None or doc.flat is None:
        return doc
    # And a way to map photo -> flat page.
    if doc.flat_map is None and doc.homography is None:
        return doc
    # Page region in the original capture.
    page = page_mask(doc.original.shape[:2], np.array(doc.corners, np.float32))
    # Trained model, if any.
    model = load_model(s.tamper_model)
    # Per-block heat: model probability, or the classical JPEG-ghost score.
    grid = (
        model.block_probability(doc.original, page)
        if model is not None
        else classical_heatmap(doc.original, page)
    )
    # Enlarge to pixel resolution.
    heat = upsample(grid, doc.original.shape[:2])
    # Carry it onto the flat page (via 3D map or homography).
    flat_heat = to_flat(heat, doc.flat.shape[:2], doc.homography, doc.flat_map)
    # Save for the review screen.
    doc.tamper_map = flat_heat
    # Known cheque: score each field.
    if doc.doc_type is DocType.CHEQUE and doc.template_homography is not None:
        # Imported here to avoid a cycle.
        from findoc.localize.templates import default_store

        # The matched template.
        template = default_store(s.templates_dir).get(doc.template_id)
        # Its size.
        tw, th = template.size
        # Flat page -> template.
        hmat = np.array(doc.template_homography, np.float64)
        # Heat in template coordinates.
        heat_t = cv2.warpPerspective(flat_heat, hmat, (tw, th))
        # 90th-percentile heat per field.
        scores = field_scores(heat_t, {f.name: f.box for f in template.fields})
        # Weighted by how much an edit in that field matters.
        weighted = {k: v * FIELD_WEIGHTS.get(k, 0.5) for k, v in scores.items()}
    else:  # any other document: the page as one region (its hottest 1%)
        # Other documents: hottest 1% of the page.
        top_heat = float(np.percentile(flat_heat, 99))
        scores = weighted = {"page": top_heat}
    # Highest-scoring field.
    top = max(weighted, key=weighted.get)
    # Scores for the report.
    evidence = {"field_scores": {k: round(v, 3) for k, v in scores.items()}, "top": top}
    # No trained model: save the classical map but do not flag.
    if model is None:
        doc.checks.append(
            CheckResult(
                id="TAMPER_REGION",
                fired=False,
                reason="Tamper model not trained (run `findoc tamper train`); classical JPEG "
                f"heatmap saved for review (hottest: '{top}', {scores[top]:.2f}).",
                evidence=evidence | {"model": None},
            )
        )
        return doc
    # Threshold chosen during training.
    threshold = model.threshold
    # Video frames: report but do not score (see below).
    if doc.kind is InputKind.VIDEO:
        # The model reads JPEG re-compression traces. A video frame went through H.264, which
        # leaves different traces across the whole frame, so the model calls every page edited
        # (a genuine cheque filmed on a phone scored 1.00). Keep the map for a reviewer to look
        # at; don't score it. Tamper evidence for videos needs a model trained on video frames.
        doc.checks.append(
            CheckResult(
                id="TAMPER_REGION",
                fired=False,
                reason="Not checked: the tamper model is trained on JPEG photos, and video frames "
                "are H.264-compressed. The heatmap is saved for review only; for a forensic "
                f"check, upload a photo (hottest region in the video: '{top}', {scores[top]:.2f}).",
                evidence=evidence | {"threshold": threshold, "skipped": "video"},
            )
        )
        return doc
    # Flag if the top weighted score reaches the threshold.
    fired = weighted[top] >= threshold
    # Add the TAMPER_REGION result.
    doc.checks.append(
        CheckResult(
            id="TAMPER_REGION",
            fired=fired,
            severity=round(weighted[top], 3) if fired else 0.0,
            # how far past (or short of) the threshold, as a confidence in [0.5, 1]
            confidence=round(min(1.0, 0.5 + abs(weighted[top] - threshold) * 5), 3),
            reason=(
                f"'{top}' looks edited (score {scores[top]:.2f}, threshold {threshold:.2f}): "
                "its compression history differs from the rest of the capture."
                if fired
                else f"No field looks edited (highest: '{top}', {scores[top]:.2f} < "
                f"{threshold:.2f})."
            ),
            evidence=evidence | {"threshold": threshold},
        )
    )
    return doc


def duplicate_stage(doc: Document, register: bool = False) -> Document:
    """Compare the cheque's handwriting with every indexed cheque of the same bank (DUPLICATE);
    with ``register`` (``findoc process --register``), add it to the index afterwards."""
    # Registered cheques only.
    if doc.registered is None or doc.template_id is None:
        return doc
    # Imported here to avoid a cycle.
    from findoc.localize.templates import default_store

    # Settings.
    s = get_settings()
    # Template.
    template = default_store(s.templates_dir).get(doc.template_id)
    # Handwriting only.
    ink = ink_image(doc.registered, template.reference)
    # MICR line, if read.
    micr = next((f.normalized for f in doc.fields if f.name == "micr" and f.normalized), None)
    # Open the duplicate index.
    index = DuplicateIndex(s.duplicate_index)
    # Best match.
    best = None
    # Search only if the index has entries.
    if len(index):
        # Same-bank comparisons, best first.
        matches = index.search(doc.template_id, ink, micr)
        # Top one.
        best = matches[0] if matches else None
        # Add the DUPLICATE result.
        doc.checks.append(_duplicate_check(best, len(matches)))
    # Optionally add this cheque to the index...
    if register:
        # ...unless it is itself a duplicate.
        if best is not None and best.duplicate:
            doc.messages.append(f"Not added to the duplicate index: matches entry {best.entry.id}")
        # Add it.
        else:
            e = index.add(doc.source.name, doc.template_id, ink, micr)
            doc.messages.append(f"Added to the duplicate index as entry {e.id} ({len(index)})")
    return doc


def _duplicate_check(best: Match | None, compared: int) -> CheckResult:
    # A duplicate:
    if best is not None and best.duplicate:
        # say why (MICR or handwriting features),
        how = (
            "identical MICR line"
            if best.same_micr
            else f"{best.inliers} handwriting features match ({best.inlier_ratio:.0%})"
        )
        # fully serious; confidence from the inlier ratio.
        return CheckResult(
            id="DUPLICATE",
            fired=True,
            severity=1.0,
            confidence=1.0 if best.same_micr else round(min(1.0, best.inlier_ratio / 0.4), 3),
            reason=f"Same cheque as '{best.entry.source}' (index entry {best.entry.id}): {how}.",
            evidence={
                "entry": best.entry.id,
                "source": best.entry.source,
                "inliers": best.inliers,
                "inlier_ratio": round(best.inlier_ratio, 3),
                "same_micr": best.same_micr,
            },
        )
    # Not a duplicate: mention the closest match.
    closest = f" (closest: {best.inliers} matching features)" if best else ""
    # Passed.
    return CheckResult(
        id="DUPLICATE",
        fired=False,
        confidence=1.0,
        reason=f"Not seen before: compared with {compared} indexed cheques of this bank{closest}.",
        evidence={"compared": compared, "closest_inliers": best.inliers if best else 0},
    )


def signature_stage(doc: Document, account: str | None = None) -> Document:
    """Compare the signature with the account's reference signatures (SIGNATURE_MISMATCH).

    The account comes from OCR (``account_number``) or is given (``findoc process --account``).
    Nothing is reported when the account is unknown or has no references."""
    # Registered cheques only.
    if doc.registered is None or doc.template_id is None:
        return doc
    # No account given:
    if account is None:
        # use the account number read by OCR.
        account = next(
            (f.normalized for f in doc.fields if f.name == "account_number" and f.normalized),
            None,
        )
    # Unknown account: cannot compare.
    if account is None:
        return doc
    # Imported here to avoid a cycle.
    from findoc.localize.templates import default_store

    # Settings.
    s = get_settings()
    # Normalised signature from the cheque.
    sig = signature_image(doc.registered, default_store(s.templates_dir).get(doc.template_id))
    if sig is None:
        return doc  # no signature at all: SIGNATURE_MISSING (Phase 2) already reports it
    # Closest distance to the account's references.
    result = SignatureStore(s.signatures_dir).compare(account, sig)
    # No references saved.
    if result is None:
        doc.messages.append(f"No reference signatures for account {account}; not compared.")
        return doc
    # Distance and number of references.
    dist, n = result
    # Too different: flag.
    fired = dist > SIGNATURE_THRESHOLD
    # Add SIGNATURE_MISMATCH; severity grows with the distance.
    doc.checks.append(
        CheckResult(
            id="SIGNATURE_MISMATCH",
            fired=fired,
            severity=round(min(1.0, dist / (2 * SIGNATURE_THRESHOLD)), 3) if fired else 0.0,
            confidence=round(min(1.0, 0.5 + abs(dist - SIGNATURE_THRESHOLD) * 2), 3),
            reason=(
                f"Signature differs from the {n} reference(s) of account {account} "
                f"(shape distance {dist:.2f} > {SIGNATURE_THRESHOLD})."
                if fired
                else f"Signature matches account {account}'s references "
                f"(distance {dist:.2f}, {n} reference(s))."
            ),
            evidence={"account": account, "distance": round(dist, 3), "references": n},
        )
    )
    return doc
