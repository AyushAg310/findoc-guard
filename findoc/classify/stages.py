"""Phase 7 pipeline stage: document type from the flat page (when a model is trained)."""

# Postpone evaluation of type hints.
from __future__ import annotations

# Loader for the trained document-type classifier (returns None if no model file exists).
from findoc.classify.doctype import load_model

# Settings tell us where the model file lives.
from findoc.config import get_settings

# DocType enum and the Document object that flows through the pipeline.
from findoc.types import DocType, Document

# Below this confidence we keep the type the user chose instead of the model's guess.
MIN_CONFIDENCE = 0.6
# Map the model's text labels to the DocType enum.
TYPES = {"cheque": DocType.CHEQUE, "invoice": DocType.INVOICE, "receipt": DocType.RECEIPT}


def classify_stage(doc: Document) -> Document:
    # Prefer the enhanced (cleaned-up) page; fall back to the plain flattened page.
    img = doc.enhanced if doc.enhanced is not None else doc.flat
    # No page yet (e.g. the page was not found): nothing to classify.
    if img is None:
        return doc
    # Load the classifier named in the settings (cached after the first load).
    model = load_model(get_settings().doctype_model)
    # No trained model available: skip this stage silently.
    if model is None:
        return doc
    # Predict: best label, its probability and the probabilities of all labels.
    label, conf, probs = model.predict(img)
    # Record the confidence in the quality report, rounded for readability.
    doc.quality["doc_type_confidence"] = round(conf, 4)
    # Only override the document type when the model is sure enough and the label is known.
    if conf >= MIN_CONFIDENCE and label in TYPES:
        doc.doc_type = TYPES[label]
    # Tell the user what the model decided, e.g. "Document type: cheque (93%)".
    doc.messages.append(f"Document type: {label} ({conf:.0%})")
    # Pass the document on to the next stage.
    return doc
