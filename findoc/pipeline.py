"""Pipeline orchestration.

A pipeline is an ordered list of stages. Each stage is a callable that takes a
:class:`~findoc.types.Document` and returns it (usually mutated). Stages are added
phase by phase.

Stage roadmap (see README):
    Phase 1  preprocess   quality gate, detection, rectification, illumination, OCR  (done)
    Phase 2  localize     cheque template alignment, field recognition, rules  (done)
    Phase 3  track        KLT tracking and keyframe selection (video)  (done)
    Phase 4  segment      learned page detection (used inside detect and track)  (done)
    Phase 5  recon3d      SfM, surface fit, ARAP flattening (video)  (done)
    Phase 6  fraud        tamper map, duplicates, signature, risk score  (done)
    Phase 7  invoices     classifier, rules + LayoutLMv3 extraction, GST checks  (done)
    Phase 8  product      FastAPI service, job queue, review UI (``app/``, ``frontend/``)
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Timing each stage.
import time

# Type for "a function".
from collections.abc import Callable

# partial fixes extra arguments of some stages.
from functools import partial

# Input path.
from pathlib import Path

# Decide photo/video and read photos.
from findoc.io import detect_kind, load_image

# Logger.
from findoc.logging import get_logger

# The Document and its log and status types.
from findoc.types import Document, InputKind, StageLog, Status

# Logger for this module.
log = get_logger(__name__)

# A stage is any function Document -> Document.
Stage = Callable[[Document], Document]


def load_stage(doc: Document) -> Document:
    # Photos are read here.
    if doc.kind is InputKind.IMAGE:
        doc.original = load_image(doc.source)
        # Report the size.
        h, w = doc.original.shape[:2]
        doc.messages.append(f"Loaded image {w}x{h}")
    return doc  # video frames are read by the Phase 3 video stage


class Pipeline:
    # Ordered (name, stage) pairs; starts with just the load stage.
    def __init__(self, stages: list[tuple[str, Stage]] | None = None) -> None:
        self.stages: list[tuple[str, Stage]] = stages or [("load", load_stage)]

    def add(self, name: str, stage: Stage) -> Pipeline:
        # Add a stage at the end.
        self.stages.append((name, stage))
        # Return self so calls can be chained.
        return self

    def run(
        self, source: Path, on_stage: Callable[[str, int, int], None] | None = None
    ) -> Document:
        """Run every stage in order. ``on_stage(name, index, total)`` is called before each
        stage (Phase 8: the API worker uses it to report progress)."""
        # A fresh document for this input.
        doc = Document(source=source, kind=detect_kind(source))
        # Run the stages in order.
        for i, (name, stage) in enumerate(self.stages):
            # Stop early once rejected or failed (e.g. too blurry).
            if doc.status is not Status.OK:
                break
            # Report progress to the caller.
            if on_stage is not None:
                on_stage(name, i, len(self.stages))
            # Start the timer.
            t0 = time.perf_counter()
            # Run the stage.
            try:
                doc = stage(doc)
                # Success.
                ok, note = True, ""
            # Any error: log it, mark the document failed, and keep the message.
            except Exception as exc:  # noqa: BLE001 - record failure, don't crash
                log.exception("Stage %s failed", name)
                doc.status = Status.FAILED
                ok, note = False, str(exc)
            # Record the stage name, time taken and outcome.
            doc.stages.append(
                StageLog(stage=name, ms=(time.perf_counter() - t0) * 1000, ok=ok, note=note)
            )
        # The finished document.
        return doc


def default_pipeline(
    ocr: bool = True, register: bool = False, account: str | None = None
) -> Pipeline:
    """The full pipeline for the current phase.

    Phase 3: load -> video -> track (video only: best frame + keyframes)
    Phase 1: -> quality -> detect -> (Phase 5: recon3d, video only) -> rectify -> enhance
    Phase 2: -> align (cheque template) -> fields -> rules
    Phase 7: (after enhance) -> classify
    Phase 6: -> tamper -> duplicate -> signature
    then:    -> ocr (full-page text, for documents that aren't known cheques)
    Phase 7: -> invoice (fields, line items, invoice checks)
    Phase 6: -> risk (score from every check that ran)
    """
    # Imported here so `findoc --help` stays fast and import cycles are impossible.
    from findoc.classify.stages import classify_stage
    from findoc.fraud.stages import (
        duplicate_stage,
        risk_stage,
        rules_stage,
        signature_stage,
        tamper_stage,
    )
    from findoc.localize.stages import align_stage, make_fields_stage
    from findoc.preprocess.stages import detect_stage, enhance_stage, quality_stage, rectify_stage
    from findoc.recognize.invoice_stage import invoice_stage
    from findoc.recognize.ocr import ocr_stage
    from findoc.recon3d.stages import recon3d_stage
    from findoc.track.stages import track_stage, video_load_stage

    # Build the full pipeline, in this order:
    pipe = Pipeline()
    # Read the video (video only).
    pipe.add("video", video_load_stage)
    # Track the page, pick the best frame and keyframes.
    pipe.add("track", track_stage)
    # Reject blurry/dark photos.
    pipe.add("quality", quality_stage)
    # Find the page corners.
    pipe.add("detect", detect_stage)
    # 3D reconstruction and flattening (video only).
    pipe.add("recon3d", recon3d_stage)
    # 2D flattening (if 3D did not run).
    pipe.add("rectify", rectify_stage)
    # Lighting correction.
    pipe.add("enhance", enhance_stage)
    # Cheque, invoice or receipt.
    pipe.add("classify", classify_stage)
    # Identify the bank and line the cheque up with its template.
    pipe.add("align", align_stage)
    # Read every field.
    pipe.add("fields", make_fields_stage(use_ocr=ocr))
    # Cheque checks: amount words vs figures, dates, codes.
    pipe.add("rules", rules_stage)
    # Edited-region heatmap.
    pipe.add("tamper", tamper_stage)
    # Was this cheque seen before?
    pipe.add("duplicate", partial(duplicate_stage, register=register))
    # Compare the signature with the account's references.
    pipe.add("signature", partial(signature_stage, account=account))
    # With OCR: full-page text and invoice reading.
    if ocr:
        pipe.add("ocr", ocr_stage)
        pipe.add("invoice", invoice_stage)
    # Combine everything into the risk score.
    pipe.add("risk", risk_stage)
    # The configured pipeline.
    return pipe


def process(
    source: str | Path, ocr: bool = True, register: bool = False, account: str | None = None
) -> Document:
    """Run the default pipeline on one input file (Phase 6 options: ``register`` adds the cheque
    to the duplicate index after checking it; ``account`` names the account whose reference
    signatures to compare with when OCR doesn't read it)."""
    # Build the pipeline and run it on the file.
    return default_pipeline(ocr=ocr, register=register, account=account).run(Path(source))
