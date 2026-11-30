"""Optical character recognition (FR-EXT-05).

The OCR engine sits behind a small interface (:class:`OcrEngine`) so it can be swapped
(EasyOCR now, PaddleOCR or TrOCR later) without touching the pipeline.

EasyOCR is an optional dependency because it pulls in PyTorch (~2 GB). Install it with
``pip install -e ".[ocr]"``. Without it, the OCR stage is skipped with a message and the
rest of the pipeline still runs.

EasyOCR internally uses CRAFT (a CNN that finds text regions) followed by a CRNN
(convolutional + recurrent network trained with CTC loss) that reads each region.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Timing model loading.
import time

# Cache the engine so it loads once.
from functools import lru_cache

# Protocol: describes what any OCR engine must provide.
from typing import Protocol

# NumPy: image arrays and box points.
import numpy as np

# Settings: cpu/cuda.
from findoc.config import get_settings

# Logger.
from findoc.logging import get_logger

# Box, document type, Document, and the word record.
from findoc.types import BBox, DocType, Document, OcrWord

# Logger for this module.
log = get_logger(__name__)


class OcrUnavailableError(RuntimeError):
    """Raised when no OCR engine is installed."""


# Any object with these methods can be used as the OCR engine (tests use a fake one).
class OcrEngine(Protocol):
    # "cpu" or "gpu".
    device: str

    def read(self, img: np.ndarray) -> list[OcrWord]:
        """Find and read all text in a page image."""
        ...

    def read_line(self, img: np.ndarray, allowlist: str | None = None) -> tuple[str, float]:
        """Read one known text region (no detection step). Returns (text, confidence)."""
        ...


def _use_gpu(device: str) -> bool:
    # Forced CPU.
    if device == "cpu":
        return False
    # Use the GPU if PyTorch is installed and sees CUDA.
    try:
        import torch

        return bool(torch.cuda.is_available())
    # No PyTorch: CPU.
    except ImportError:
        return False


class EasyOcrEngine:
    def __init__(self, languages: tuple[str, ...] = ("en",), device: str = "auto") -> None:
        # EasyOCR is an optional dependency.
        try:
            import easyocr
        # Not installed: explain how to install it.
        except ImportError as exc:
            raise OcrUnavailableError(
                'EasyOCR is not installed. Run: pip install -e ".[ocr]"'
            ) from exc
        # Decide GPU or CPU.
        gpu = _use_gpu(device)
        # Remember for reports.
        self.device = "gpu" if gpu else "cpu"
        # Tell the user the first load is slow.
        log.info("Loading EasyOCR (gpu=%s); first run downloads model weights", gpu)
        # The EasyOCR reader (detector + recogniser).
        self._reader = easyocr.Reader(list(languages), gpu=gpu, verbose=False)

    def read(self, img: np.ndarray) -> list[OcrWord]:
        # Words found on the page.
        words: list[OcrWord] = []
        # EasyOCR returns each text box's 4 corner points, text and confidence.
        for points, text, conf in self._reader.readtext(img):
            # Corners as an array.
            pts = np.asarray(points, dtype=np.float32)
            # Store as an OcrWord with an axis-aligned box around the corners.
            words.append(
                OcrWord(
                    text=str(text),
                    confidence=round(float(conf), 4),
                    bbox=BBox(
                        x0=float(pts[:, 0].min()),
                        y0=float(pts[:, 1].min()),
                        x1=float(pts[:, 0].max()),
                        y1=float(pts[:, 1].max()),
                    ),
                )
            )
        # All words.
        return words

    def read_line(self, img: np.ndarray, allowlist: str | None = None) -> tuple[str, float]:
        # recognize() skips CRAFT text detection and reads the whole crop as one line.
        # Read the crop with an optional character allowlist (e.g. digits only).
        results = self._reader.recognize(img, allowlist=allowlist, detail=1, paragraph=False)
        # Nothing read.
        if not results:
            return "", 0.0
        # Text pieces...
        texts = [str(r[1]) for r in results]
        # ...and their confidences.
        confs = [float(r[2]) for r in results]
        # Joined text and average confidence.
        return " ".join(texts), sum(confs) / len(confs)


@lru_cache(maxsize=1)
def get_engine() -> OcrEngine:
    """Create the OCR engine once per process (model loading is slow)."""
    # Build it on the configured device.
    return EasyOcrEngine(device=get_settings().device)


def load_engine() -> tuple[OcrEngine, float | None]:
    """Get the cached engine; also return load time in ms if this call created it."""
    # The cache's statistics (to know whether the engine exists yet).
    info = getattr(get_engine, "cache_info", None)
    # True if this call will create the engine.
    first = info is not None and info().currsize == 0
    # Start the timer.
    t0 = time.perf_counter()
    # Get (or create) the engine.
    engine = get_engine()
    # Load time only on the first call.
    return engine, (time.perf_counter() - t0) * 1000 if first else None


def note_engine_load(doc: Document, engine: OcrEngine, load_ms: float | None) -> None:
    """Record model-load time separately so stage timings show recognition cost."""
    # Only when the model was just loaded:
    if load_ms is not None:
        # record the time,
        doc.quality["ocr_model_load_ms"] = round(load_ms, 1)
        # which device,
        device = getattr(engine, "device", "unknown")
        # and tell the user.
        doc.messages.append(f"OCR model loaded on {device} in {load_ms / 1000:.1f} s")


def words_to_text(words: list[OcrWord], line_tol: float = 0.6) -> str:
    """Join words into reading-order text: group by line (similar y), then sort by x."""
    # No words: empty text.
    if not words:
        return ""
    # Sort words top to bottom by their vertical centre.
    items = sorted(words, key=lambda w: (w.bbox.y0 + w.bbox.y1) / 2)
    # Words grouped into lines.
    lines: list[list[OcrWord]] = []
    # For each word:
    for w in items:
        # its vertical centre,
        cy = (w.bbox.y0 + w.bbox.y1) / 2
        # its height.
        height = max(1.0, w.bbox.y1 - w.bbox.y0)
        # Compare with the last word placed.
        if lines:
            last = lines[-1][-1]
            last_cy = (last.bbox.y0 + last.bbox.y1) / 2
            # Close enough vertically: same line.
            if abs(cy - last_cy) < line_tol * height:
                lines[-1].append(w)
                continue
        # Otherwise start a new line.
        lines.append([w])
    # Each line's words left to right, lines top to bottom.
    return "\n".join(" ".join(w.text for w in sorted(ln, key=lambda w: w.bbox.x0)) for ln in lines)


def ocr_stage(doc: Document) -> Document:
    """Full-page OCR for documents without a template (cheque fields are read in Phase 2's
    field stage instead)."""
    # Prefer the enhanced page.
    img = doc.enhanced if doc.enhanced is not None else doc.flat
    # Skip if no page, or a cheque (its fields are read box by box instead).
    if img is None or doc.doc_type is DocType.CHEQUE:
        return doc
    # Load the OCR engine...
    try:
        engine, load_ms = load_engine()
    # ...or skip if it is not installed.
    except OcrUnavailableError as exc:
        doc.messages.append(f"OCR skipped: {exc}")
        return doc
    # Record load time if it was just loaded.
    note_engine_load(doc, engine, load_ms)
    # Find and read all text.
    doc.words = engine.read(img)
    # Plain text in reading order.
    doc.full_text = words_to_text(doc.words)
    # Average confidence of the words.
    if doc.words:
        mean_conf = sum(w.confidence for w in doc.words) / len(doc.words)
        doc.quality["ocr_mean_confidence"] = round(mean_conf, 4)
    # Summary.
    doc.messages.append(f"OCR found {len(doc.words)} text regions")
    return doc
