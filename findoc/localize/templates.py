"""Cheque templates: a blank reference image plus the boxes where each field is written.

Cheques are fixed-layout documents (CTS-2010), so once we know which bank's leaf we are
looking at and how the photo maps onto that leaf, every field's position is known. This is
cheaper and more reliable than learning to find fields, which is why cheques use templates
and variable-layout invoices use a learned model (Phase 7).

Templates live on disk as::

    <templates_dir>/<ID>/reference.png
    <templates_dir>/<ID>/template.json   {"id", "name", "fields": [{name, box, kind, allowlist}]}

so an administrator can register a new bank from a scanned blank cheque (FR-APP-08): with
``findoc templates``, or in the web UI's template editor (Phase 8). The built-in set is the
twelve fictional banks from :mod:`findoc.synth.cheque`; templates in ``templates_dir`` are
added to it (a custom template with a built-in's id replaces it). Every template is scaled to
the standard leaf width (1624 px), because registration compares a photo against all of them
at one scale.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# template.json files.
import json

# Template record.
from dataclasses import asdict, dataclass

# Cache the template stores.
from functools import lru_cache

# Template folders.
from pathlib import Path

# OpenCV: resizing and drawing.
import cv2

# NumPy: image arrays.
import numpy as np

# Image reading/writing.
from findoc.io import load_image, save_image

# Built-in fictional banks and their field layouts.
from findoc.synth.cheque import BANKS, TEMPLATE_SIZE, FieldSpec, field_specs, render_blank


# One bank's blank cheque and where each field is on it.
@dataclass
class ChequeTemplate:
    # Short code, e.g. "SBK".
    id: str
    # Bank name.
    name: str
    reference: np.ndarray  # BGR blank leaf
    # Field boxes (payee, amount, date...).
    fields: list[FieldSpec]

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) of the reference image."""
        # Image size...
        h, w = self.reference.shape[:2]
        # ...as (width, height).
        return w, h

    def field(self, name: str) -> FieldSpec:
        # Find a field by name.
        for f in self.fields:
            if f.name == name:
                return f
        # Unknown field.
        raise KeyError(name)

    def save(self, root: Path) -> Path:
        # One folder per template.
        folder = root / self.id
        # Create it.
        folder.mkdir(parents=True, exist_ok=True)
        # Save the blank cheque image.
        save_image(folder / "reference.png", self.reference)
        # And the field layout as JSON.
        meta = {"id": self.id, "name": self.name, "fields": [asdict(f) for f in self.fields]}
        (folder / "template.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        # Folder written.
        return folder

    @classmethod
    def load(cls, folder: Path) -> ChequeTemplate:
        # Read the layout.
        meta = json.loads((folder / "template.json").read_text(encoding="utf-8"))
        # Rebuild the field boxes.
        fields = [
            FieldSpec(f["name"], tuple(f["box"]), f["kind"], f.get("allowlist"), f.get("cells", 1))  # type: ignore[arg-type]
            for f in meta["fields"]
        ]
        # Load the image and scale to the standard width.
        return cls(meta["id"], meta["name"], load_image(folder / "reference.png"), fields).scaled()

    def scaled(self, width: int = TEMPLATE_SIZE[0]) -> ChequeTemplate:
        """This template at the standard leaf width (boxes scaled with the image)."""
        # Current size.
        w, h = self.size
        # Already standard.
        if w == width:
            return self
        # Scale factor.
        s = width / w
        # Resize the blank cheque.
        ref = cv2.resize(self.reference, (width, round(h * s)), interpolation=cv2.INTER_AREA)
        # Scale every box by the same factor.
        fields = [
            FieldSpec(f.name, tuple(round(v * s) for v in f.box), f.kind, f.allowlist, f.cells)  # type: ignore[arg-type]
            for f in self.fields
        ]
        # Scaled copy.
        return ChequeTemplate(self.id, self.name, ref, fields)


class TemplateStore:
    # Templates by id.
    def __init__(self, templates: list[ChequeTemplate]) -> None:
        self.templates = {t.id: t for t in templates}

    # Iterate over the templates.
    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.templates.values())

    # Number of templates.
    def __len__(self) -> int:
        return len(self.templates)

    # Template by id.
    def get(self, template_id: str) -> ChequeTemplate:
        return self.templates[template_id]

    @classmethod
    def from_dir(cls, root: Path) -> TemplateStore:
        # Subfolders that contain a template.json.
        folders = sorted(p for p in root.iterdir() if (p / "template.json").exists())
        # Load them all.
        return cls([ChequeTemplate.load(p) for p in folders])

    # Save every template.
    def save(self, root: Path) -> list[Path]:
        return [t.save(root) for t in self]


@lru_cache(maxsize=1)
def builtin_store() -> TemplateStore:
    """Templates for the fictional synthetic banks (rendered once, then cached)."""
    # Render each fictional bank's blank cheque with its field layout.
    return TemplateStore(
        [
            ChequeTemplate(code, style.name, render_blank(style), field_specs(style))
            for code, style in BANKS.items()
        ]
    )


def _dir_signature(root: Path) -> tuple:
    # (folder name, modification time) of every template: changes when a template is added or
    # edited.
    return tuple(
        (p.parent.name, p.stat().st_mtime_ns) for p in sorted(root.glob("*/template.json"))
    )


@lru_cache(maxsize=4)
# Cached by folder and that signature, so templates are re-read only after a change.
def _custom_store(root: Path, signature: tuple) -> TemplateStore:  # noqa: ARG001 - cache key
    return TemplateStore.from_dir(root)


def custom_store(templates_dir: Path | None) -> TemplateStore:
    """Templates saved in ``templates_dir`` (re-read only when one is added or changed)."""
    # No custom folder: empty store.
    if not templates_dir or not templates_dir.is_dir():
        return TemplateStore([])
    # Cached load.
    return _custom_store(templates_dir.resolve(), _dir_signature(templates_dir))


def default_store(templates_dir: Path | None = None) -> TemplateStore:
    """The built-in banks plus the templates in ``templates_dir`` (same id: custom wins)."""
    # User-added templates (e.g. real banks, kept private).
    custom = custom_store(templates_dir)
    # None: just the built-in ones.
    if not len(custom):
        return builtin_store()
    # Built-in plus custom; a custom template with the same id replaces the built-in.
    merged = {t.id: t for t in builtin_store()} | {t.id: t for t in custom}
    # Combined store.
    return TemplateStore(list(merged.values()))


def draw_fields(img: np.ndarray, template: ChequeTemplate) -> np.ndarray:
    """Overlay the template's field boxes and names on a registered cheque image."""
    # Draw on a copy.
    out = img.copy()
    # Colour per field kind (orange handwritten, blue printed, green signature).
    colours = {"handwritten": (0, 140, 255), "printed": (200, 120, 0), "signature": (0, 160, 0)}
    # Draw each field box with its name.
    for f in template.fields:
        x0, y0, x1, y1 = f.box
        c = colours.get(f.kind, (0, 0, 255))
        cv2.rectangle(out, (x0, y0), (x1, y1), c, 2)
        cv2.putText(out, f.name, (x0 + 3, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
    return out
