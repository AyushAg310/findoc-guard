"""Command-line interface: ``findoc --help``."""

# Postpone evaluation of type hints.
from __future__ import annotations

# Result JSON.
import json

# File paths.
from pathlib import Path

# NumPy: corner arrays.
import numpy as np

# Typer builds the command-line interface from function signatures.
import typer

# Coloured console output.
from rich.console import Console

# Tables in the console.
from rich.table import Table

# Package version.
from findoc import __version__

# Settings.
from findoc.config import get_settings

# Saving images.
from findoc.io import save_image

# Logging setup.
from findoc.logging import setup_logging

# Run the pipeline on one file.
from findoc.pipeline import process

# Document type.
from findoc.types import Document

# The main `findoc` command.
app = typer.Typer(
    name="findoc",
    help="FinDoc Guard: 3D-aware cheque and invoice processing with fraud detection.",
    no_args_is_help=True,
    add_completion=False,
)
# Console for output.
console = Console()


# `findoc version`
@app.command()
def version() -> None:
    """Print the installed version."""
    console.print(f"findoc-guard {__version__}")


def save_artifacts(doc: Document, save_dir: Path) -> list[Path]:
    """Write the annotated original, flat page, enhanced page and registered cheque."""
    # Imported here so `findoc --help` stays fast.
    from findoc.config import get_settings
    from findoc.localize.templates import default_store, draw_fields
    from findoc.preprocess.detect import draw_detection

    # Files written.
    written: list[Path] = []
    # Input file name without extension.
    stem = doc.source.stem
    # Video: tracking video, keyframes, best frame, 3D outputs.
    if doc.frames:  # video input
        # Video visualisations.
        from findoc.track.viz import keyframe_sheet, write_tracking_video

        # Annotated tracking video.
        written.append(write_tracking_video(doc, save_dir / f"{stem}_tracking.mp4"))
        # Keyframe contact sheet.
        if doc.keyframes:
            written.append(save_dir / f"{stem}_keyframes.jpg")
            save_image(written[-1], keyframe_sheet(doc))
        # The best frame.
        if doc.original is not None:
            written.append(save_dir / f"{stem}_best.jpg")
            save_image(written[-1], doc.original)
        # 3D point cloud, mesh, preview.
        if doc.recon is not None:
            # 3D export.
            from findoc.recon3d.export import save_recon

            # Save them.
            written += save_recon(doc.recon, save_dir, stem)
    # Photo with the detected outline.
    if doc.original is not None and doc.corners is not None:
        # Draw it.
        overlay = draw_detection(doc.original, np.array(doc.corners, dtype=np.float32))
        written.append(save_dir / f"{stem}_detected.jpg")
        save_image(written[-1], overlay)
    # Flattened page.
    if doc.flat is not None:
        written.append(save_dir / f"{stem}_flat.png")
        save_image(written[-1], doc.flat)
    # Lighting-corrected page.
    if doc.enhanced is not None:
        written.append(save_dir / f"{stem}_enhanced.png")
        save_image(written[-1], doc.enhanced)
    # Tamper heatmap over the page.
    if doc.tamper_map is not None and doc.flat is not None:
        # Overlay helper.
        from findoc.fraud.viz import tamper_overlay

        written.append(save_dir / f"{stem}_tamper.jpg")
        save_image(written[-1], tamper_overlay(doc.flat, doc.tamper_map))
    # Registered cheque with field boxes.
    if doc.registered is not None and doc.template_id:
        # Its template.
        template = default_store(get_settings().templates_dir).get(doc.template_id)
        written.append(save_dir / f"{stem}_fields.png")
        save_image(written[-1], draw_fields(doc.registered, template))
    # Paths.
    return written


# `findoc process FILE`
@app.command("process")
def process_cmd(
    # Input file (must exist).
    source: Path = typer.Argument(..., exists=True, dir_okay=False, help="Image or video file"),
    # Optional JSON output.
    out: Path | None = typer.Option(None, "--out", "-o", help="Write result JSON here"),
    # Optional folder for images.
    save_dir: Path | None = typer.Option(
        None,
        "--save-dir",
        "-s",
        help="Save detected/flat/enhanced images (video: tracking video, keyframes) here",
    ),
    # OCR on/off.
    ocr: bool = typer.Option(True, "--ocr/--no-ocr", help="Run OCR (needs the [ocr] extra)"),
    # Debug logging.
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging"),
    # Add to the duplicate index.
    register: bool = typer.Option(
        False, "--register", help="Add this cheque to the duplicate index after checking it"
    ),
    # Account for signature comparison.
    account: str | None = typer.Option(
        None, "--account", help="Account whose reference signatures to compare with"
    ),
) -> None:
    """Run the pipeline on one photo or video."""
    # Settings.
    settings = get_settings()
    # Configure logging.
    setup_logging("DEBUG" if verbose else settings.log_level)

    # Run the pipeline.
    doc = process(source, ocr=ocr, register=register, account=account)
    # JSON-ready result.
    result = doc.result()

    # Stage timing table.
    table = Table(title=f"FinDoc Guard - {source.name}")
    table.add_column("Stage")
    table.add_column("ms", justify="right")
    table.add_column("OK")
    # One row per stage.
    for s in doc.stages:
        table.add_row(s.stage, f"{s.ms:.1f}", "yes" if s.ok else f"no: {s.note}")
    # Show it.
    console.print(table)

    # Video: tracking summary and keyframes.
    if doc.tracking:
        console.print(
            "Tracking: " + ", ".join(f"{k}={v}" for k, v in doc.tracking.items()), highlight=False
        )
        console.print(f"Keyframes: {[k.frame for k in doc.keyframes]}", highlight=False)
    # 3D summary.
    if doc.recon3d:
        console.print(
            "3D: " + ", ".join(f"{k}={v}" for k, v in doc.recon3d.items()), highlight=False
        )
    # Quality measurements.
    if doc.quality:
        console.print(
            "Quality: " + ", ".join(f"{k}={v}" for k, v in doc.quality.items()), highlight=False
        )
    # Status colour.
    colour = {"ok": "green", "rejected_quality": "yellow"}.get(doc.status.value, "red")
    # Status.
    console.print(f"Status: [bold {colour}]{doc.status.value}[/]")
    # Messages.
    for msg in doc.messages:
        console.print(f"  - {msg}")
    # Fields table.
    if doc.fields:
        # Title: bank for cheques, type otherwise.
        title = (
            f"Cheque fields ({doc.template_id})"
            if doc.template_id
            else f"{doc.doc_type.value.title()} fields"
        )
        # Table.
        ft = Table(title=title)
        # Columns.
        for col in ("Field", "Read", "Validated", "Conf"):
            ft.add_column(col)
        # One row per field (invalid in red).
        for f in doc.fields:
            ok = f.normalized is not None
            ft.add_row(
                f.name, f.value, f.normalized if ok else "[red]invalid[/]", f"{f.confidence:.2f}"
            )
        # Show.
        console.print(ft)
    # Invoice line items.
    if doc.line_items:
        # Table.
        lt = Table(title="Line items")
        # Columns.
        for col in ("#", "Description", "HSN", "Qty", "Rate", "Amount"):
            lt.add_column(col)
        # Rows.
        for it in doc.line_items:
            n = it.get("normalized", {})
            lt.add_row(
                str(it["row"]),
                it.get("desc", ""),
                n.get("hsn") or "",
                n.get("qty") or "",
                n.get("rate") or "",
                n.get("amount") or "",
            )
        # Show.
        console.print(lt)
    # Checks: FLAG or pass with the reason.
    if doc.checks:
        # Table.
        ct = Table(title="Checks")
        # Columns.
        for col in ("Check", "Result", "Reason"):
            ct.add_column(col)
        # Rows.
        for c in doc.checks:
            ct.add_row(c.id, "[red]FLAG[/]" if c.fired else "[green]pass[/]", c.reason)
        # Show.
        console.print(ct)
    # Risk score in its band colour.
    if doc.risk:
        band = doc.risk["band"]
        colour = {"low": "green", "medium": "yellow", "high": "red"}[band]
        console.print(f"Risk score: [bold {colour}]{doc.risk['score']}/100 ({band})[/]")
    # Full-page OCR text.
    if doc.full_text:
        console.print("[bold]Text:[/]")
        console.print(doc.full_text, highlight=False)

    # Save images if asked.
    if save_dir:
        for path in save_artifacts(doc, save_dir):
            console.print(f"Saved {path}")
    # Write the JSON if asked.
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        console.print(f"Result written to {out}")

    # Non-zero exit code on failure.
    if doc.status.value == "failed":
        raise typer.Exit(code=1)


# `findoc synth`: generate synthetic data.
@app.command()
def synth(
    n: int = typer.Option(10, "--n", help="Number of photos or videos"),
    out_dir: Path | None = typer.Option(None, "--out", "-o", help="Default: data/synthetic/<kind>"),
    kind: str = typer.Option(
        "page", help="'page' (generic document), 'cheque', 'video' or 'invoice' (GST)"
    ),
    seed: int = typer.Option(0, help="Random seed (same seed = same photos)"),
    blur: float = typer.Option(0.0, help="Gaussian blur sigma, to simulate camera shake"),
    fraud_rate: float = typer.Option(
        0.4, help="Cheques only: share with a fraud condition (mismatch/stale/postdated/unsigned)"
    ),
    seconds: float = typer.Option(4.0, help="Videos only: clip length"),
    bend: str = typer.Option(
        "flat", help="Videos only: page shape: flat, wave, curl, curl2 (both ends) or fold"
    ),
) -> None:
    """Generate synthetic photos with ground truth (labels.json)."""
    # Default folder.
    out_dir = out_dir or Path("data/synthetic") / kind
    # Generic pages.
    if kind == "page":
        from findoc.synth.photo import generate

        paths = generate(n, out_dir, seed=seed, blur_sigma=blur)
    # Cheques.
    elif kind == "cheque":
        from findoc.synth.dataset import generate_cheques

        paths = generate_cheques(n, out_dir, seed=seed, blur_sigma=blur, fraud_rate=fraud_rate)
    # Invoices.
    elif kind == "invoice":
        from findoc.synth.invoice import generate_invoices

        paths = generate_invoices(n, out_dir, seed=seed, fraud_rate=fraud_rate, blur_sigma=blur)
    # Videos (optionally bent paper).
    elif kind == "video":
        from findoc.synth.surface import BEND_KINDS
        from findoc.synth.video import generate_videos

        # Check the bend name.
        if bend not in BEND_KINDS:
            raise typer.BadParameter(f"bend must be one of {', '.join(BEND_KINDS)}")
        # Generate.
        paths = generate_videos(
            n, out_dir, seed=seed, fraud_rate=fraud_rate, seconds=seconds, bend=bend
        )
    # Unknown kind.
    else:
        raise typer.BadParameter("kind must be 'page', 'cheque', 'video' or 'invoice'")
    # Word for the message.
    what = "videos" if kind == "video" else "photos"
    console.print(f"Wrote {len(paths)} {what} and labels.json to {out_dir}")


# `findoc segment ...` sub-commands.
segment_app = typer.Typer(help="Learned page detection (Phase 4).", no_args_is_help=True)
app.add_typer(segment_app, name="segment")


# `findoc segment train`
@segment_app.command("train")
def segment_train(
    out: Path = typer.Option(Path("models/docseg.onnx"), "--out", "-o", help="ONNX model to write"),
    samples: int = typer.Option(20000, help="Synthetic training images per epoch"),
    epochs: int = typer.Option(12),
    batch_size: int = typer.Option(16, "--batch-size"),
    workers: int = typer.Option(
        -1, help="Data-generation worker processes (-1 = CPU cores minus 2, at most 8)"
    ),
    device: str = typer.Option("auto", help="'auto', 'cuda' or 'cpu'"),
) -> None:
    """Train the document segmenter on synthetic data and export it to ONNX (needs PyTorch)."""
    # PyTorch needed.
    try:
        from findoc.segment.train import train
    except ImportError as exc:
        raise typer.BadParameter(
            f'Training needs PyTorch ({exc}). Install it, e.g. pip install -e ".[ocr]"'
        ) from exc
    # Train and export.
    result = train(
        out,
        samples=samples,
        epochs=epochs,
        batch_size=batch_size,
        workers=workers,
        device=device,
        log=console.print,
    )
    # Summary.
    console.print(
        f"Best validation IoU {result.best_val_iou:.4f} on {result.device} in "
        f"{result.seconds / 60:.1f} min; model written to {result.onnx_path}"
    )


# `findoc segment check IMAGE`
@segment_app.command("check")
def segment_check(
    image: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(Path("outputs/segment_check.jpg"), "--out", "-o"),
) -> None:
    """Show what the segmenter sees on one image: probability mask and the fitted outline."""
    # OpenCV.
    import cv2

    from findoc.io import load_image
    from findoc.segment.infer import load_segmenter

    # Load the U-Net.
    model = load_segmenter(str(get_settings().segmenter_model))
    # Not trained.
    if model is None:
        raise typer.BadParameter(f"No model at {get_settings().segmenter_model}; train one first")
    # Read the image.
    img = load_image(image)
    # Segment.
    seg = model.segment(img)
    # Probability as colours.
    heat = cv2.applyColorMap((seg.mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
    # Blend with the photo.
    view = cv2.addWeighted(img, 0.6, heat, 0.4, 0)
    # Draw the outline.
    if seg.corners is not None:
        cv2.polylines(view, [seg.corners.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 3)
    # Save.
    save_image(out, view)
    console.print(f"agreement {seg.agreement:.3f}; saved {out}")


# `findoc calibrate SOURCE`
@app.command()
def calibrate(
    source: Path = typer.Argument(..., exists=True, help="Video or folder of checkerboard photos"),
    board: str = typer.Option("9x6", help="Inner corners per row x per column"),
    step: int = typer.Option(10, help="Use every n-th video frame"),
    save: bool = typer.Option(False, "--save", help="Write FINDOC_FOCAL_PX to .env"),
) -> None:
    """Measure the camera's focal length from a printed checkerboard (improves 3D)."""
    # Calibration.
    from findoc.recon3d.calibrate import calibrate as run_calibration
    from findoc.recon3d.calibrate import load_images, save_focal

    # "9x6" -> (9, 6).
    cols, rows = (int(x) for x in board.lower().split("x"))
    # Calibrate.
    try:
        cal = run_calibration(load_images(source, step), (cols, rows))
    # Board not found often enough.
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    # Result.
    console.print(
        f"Focal length {cal.focal_px:.1f} px at {cal.size[0]}x{cal.size[1]} "
        f"(horizontal field of view {cal.hfov_deg:.1f} deg); {cal.views} views, "
        f"reprojection error {cal.rms_px:.2f} px"
    )
    # Save to .env...
    if save:
        console.print(f"Saved FINDOC_FOCAL_PX to {save_focal(cal.focal_px)}")
    # ...or say how.
    else:
        console.print(f"To use it: set FINDOC_FOCAL_PX={cal.focal_px:.1f} (or rerun with --save)")


# `findoc templates ...`
templates_app = typer.Typer(help="Manage cheque templates.", no_args_is_help=True)
app.add_typer(templates_app, name="templates")


# `findoc templates list`
@templates_app.command("list")
def templates_list() -> None:
    """Show the templates in use."""
    from findoc.localize.templates import default_store

    # Templates.
    store = default_store(get_settings().templates_dir)
    # One line each.
    for t in store:
        console.print(f"{t.id}  {t.name}  {t.size[0]}x{t.size[1]}  fields={len(t.fields)}")


# `findoc templates export`
@templates_app.command("export")
def templates_export(out_dir: Path = typer.Option(Path("data/templates"), "--out", "-o")) -> None:
    """Write the built-in templates to a folder (edit them or add your own, then set
    FINDOC_TEMPLATES_DIR to that folder)."""
    from findoc.localize.templates import builtin_store

    # Save the built-in templates.
    for path in builtin_store().save(out_dir):
        console.print(f"Wrote {path}")


# Run directly as a script.
if __name__ == "__main__":
    app()


# `findoc tamper ...`
tamper_app = typer.Typer(help="Tamper detection model (Phase 6).", no_args_is_help=True)
app.add_typer(tamper_app, name="tamper")


# `findoc tamper train`
@tamper_app.command("train")
def tamper_train(
    out: Path = typer.Option(Path("models/tamper.pkl"), "--out", "-o", help="Model file to write"),
    samples: int = typer.Option(80, help="Clean + forged training cheque pairs"),
    val_samples: int = typer.Option(40, "--val-samples", help="Validation pairs"),
    workers: int = typer.Option(-1, help="Processes rendering captures; -1 = CPU cores - 1"),
    seed: int = typer.Option(0),
) -> None:
    """Train the tamper classifier on synthetic clean and forged cheques (CPU, minutes)."""
    from findoc.fraud.tamper_train import train

    # Train.
    model = train(out, samples, val_samples, seed, workers, log=console.print)
    # Validation results.
    m = model.meta
    # Summary.
    console.print(
        f"Saved {out}: forged cheques caught {m['detection_rate']:.0%}, clean cheques flagged "
        f"{m['false_alarm_rate']:.0%} (threshold {m['threshold']}), AUC {m['image_auc']}, "
        f"edited field named correctly {m['top_field_correct']:.0%}; {m['seconds']:.0f} s"
    )


# `findoc tamper check IMAGE`
@tamper_app.command("check")
def tamper_check(
    image: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(Path("outputs/tamper_check.jpg"), "--out", "-o"),
) -> None:
    """Tamper heatmap of a whole image (no page detection): what the detector sees."""
    from findoc.config import get_settings
    from findoc.fraud.tamper import classical_heatmap, load_model, upsample
    from findoc.fraud.viz import tamper_overlay
    from findoc.io import load_image

    # Image.
    img = load_image(image)
    # Whole image counts as page.
    page = np.ones(img.shape[:2], bool)
    # Model (or None).
    model = load_model(get_settings().tamper_model)
    # Block heat.
    grid = model.block_probability(img, page) if model else classical_heatmap(img, page)
    # Pixel heat.
    heat = upsample(grid, img.shape[:2])
    # Save the overlay.
    save_image(out, tamper_overlay(img, heat))
    # Which method.
    kind = "model" if model else "classical JPEG ghost (no model trained)"
    console.print(f"{kind}: hottest 1% of blocks {np.percentile(grid, 99):.2f}; saved {out}")


# `findoc index ...`
index_app = typer.Typer(help="Duplicate-cheque index (Phase 6).", no_args_is_help=True)
app.add_typer(index_app, name="index")


# `findoc index list`
@index_app.command("list")
def index_list() -> None:
    """List the cheques in the duplicate index."""
    from findoc.config import get_settings
    from findoc.fraud.duplicates import DuplicateIndex

    # Open the index.
    idx = DuplicateIndex(get_settings().duplicate_index)
    # Table.
    t = Table(title=f"Duplicate index ({idx.root}): {len(idx)} cheques")
    # Columns.
    for col in ("Entry", "Source", "Bank", "MICR"):
        t.add_column(col)
    # Rows.
    for e in idx.entries:
        t.add_row(e.id, e.source, e.template_id, e.micr or "")
    console.print(t)


# `findoc index clear`
@index_app.command("clear")
def index_clear(
    yes: bool = typer.Option(False, "--yes", help="Don't ask for confirmation"),
) -> None:
    """Delete every entry of the duplicate index."""
    # Folder deletion.
    import shutil

    from findoc.config import get_settings

    # Index folder.
    root = get_settings().duplicate_index
    # Nothing to delete.
    if not root.exists():
        console.print("The index is already empty.")
        return
    # Ask first unless --yes.
    if not yes and not typer.confirm(f"Delete the duplicate index in {root}?"):
        raise typer.Exit(1)
    # Delete.
    shutil.rmtree(root)
    console.print(f"Deleted {root}")


# `findoc signatures ...`
signatures_app = typer.Typer(
    help="Reference signatures per account (Phase 6).", no_args_is_help=True
)
app.add_typer(signatures_app, name="signatures")


# `findoc signatures add ACCOUNT CHEQUES...`
@signatures_app.command("add")
def signatures_add(
    account: str = typer.Argument(..., help="Account number"),
    cheques: list[Path] = typer.Argument(..., exists=True, dir_okay=False, help="Cheque photos"),
) -> None:
    """Store the signature of each cheque photo as a reference for ACCOUNT."""
    from findoc.config import get_settings
    from findoc.fraud.signature import SignatureStore, signature_image
    from findoc.localize.templates import default_store
    from findoc.pipeline import default_pipeline

    # Settings.
    s = get_settings()
    # Signature store.
    store = SignatureStore(s.signatures_dir)
    # Pipeline without OCR...
    pipe = default_pipeline(ocr=False)
    # ...and without fraud stages (only up to registration).
    pipe.stages = [
        st
        for st in pipe.stages
        if st[0] not in {"tamper", "duplicate", "signature", "rules", "risk"}
    ]
    # For each cheque photo:
    for path in cheques:
        # process it,
        doc = pipe.run(path)
        # skip if no bank matched,
        if doc.registered is None or doc.template_id is None:
            console.print(f"[yellow]{path.name}: no cheque template matched; skipped[/]")
            continue
        # extract the signature,
        sig = signature_image(doc.registered, default_store(s.templates_dir).get(doc.template_id))
        # skip if none,
        if sig is None:
            console.print(f"[yellow]{path.name}: no signature found; skipped[/]")
            continue
        # save it.
        console.print(f"{path.name}: saved {store.add(account, sig)}")


# `findoc signatures list`
@signatures_app.command("list")
def signatures_list() -> None:
    """Accounts with reference signatures."""
    from findoc.config import get_settings
    from findoc.fraud.signature import SignatureStore

    # Store.
    store = SignatureStore(get_settings().signatures_dir)
    # Accounts and counts.
    accounts = store.accounts()
    # None.
    if not accounts:
        console.print(f"No reference signatures in {store.root}")
    # One line each.
    for acc, n in accounts.items():
        console.print(f"{acc}: {n} reference(s)")


# `findoc export RESULTS... -o file.xlsx`
@app.command("export")
def export_cmd(
    results: list[Path] = typer.Argument(
        ..., exists=True, dir_okay=False, help="Result JSON files from `findoc process --out`"
    ),
    out: Path = typer.Option(Path("outputs/export.xlsx"), "--out", "-o", help="Workbook to write"),
) -> None:
    """Export processed documents to an Excel workbook (documents, fields, line items, checks)."""
    from findoc.export.excel import load_results, write_workbook

    # Write the workbook.
    path = write_workbook(load_results(results), out)
    console.print(f"Wrote {path} ({len(results)} documents)")


# `findoc classify ...`
classify_app = typer.Typer(help="Document-type classifier (Phase 7).", no_args_is_help=True)
app.add_typer(classify_app, name="classify")


# `findoc classify train`
@classify_app.command("train")
def classify_train(
    out: Path = typer.Option(Path("models/doctype.pkl"), "--out", "-o"),
    per_class: int = typer.Option(150, "--per-class", help="Training pages per class"),
    workers: int = typer.Option(-1, help="Processes rendering pages; -1 = CPU cores - 1"),
) -> None:
    """Train the cheque / invoice / receipt / other classifier on synthetic pages (CPU)."""
    from findoc.classify.doctype import train

    # Train.
    m = train(out, per_class=per_class, workers=workers, log=console.print)
    # Summary.
    console.print(
        f"Saved {out}: validation accuracy {m.meta['accuracy']:.1%} "
        f"({m.meta['val_per_class']} pages per class); {m.meta['seconds']:.0f} s"
    )


# `findoc invoice ...`
invoice_app = typer.Typer(help="Invoice field extraction (Phase 7).", no_args_is_help=True)
app.add_typer(invoice_app, name="invoice")


# `findoc invoice train`
@invoice_app.command("train")
def invoice_train(
    out: Path = typer.Option(Path("models/invoice_layoutlmv3"), "--out", "-o"),
    base: str = typer.Option(
        "microsoft/layoutlmv3-base",
        help="Pre-trained model to fine-tune ('tiny' = offline test model)",
    ),
    samples: int = typer.Option(1500, help="Synthetic invoices per epoch"),
    epochs: int = typer.Option(2, help="Validation F1 plateaued after epoch 1 on an RTX 3050"),
    batch_size: int = typer.Option(4, "--batch-size"),
    device: str = typer.Option("auto", help="'auto', 'cuda' or 'cpu'"),
    workers: int = typer.Option(-1, help="Processes rendering invoices; -1 = CPU cores - 2"),
) -> None:
    """Fine-tune LayoutLMv3 to tag invoice fields (needs the [layout] extra; GPU recommended)."""
    # Needs transformers.
    try:
        from findoc.recognize.layout import train
    except ImportError as exc:
        raise typer.BadParameter(f'{exc}. Install with: pip install -e ".[layout]"') from exc
    # Fine-tune.
    rec = train(
        out,
        base,
        samples=samples,
        epochs=epochs,
        batch_size=batch_size,
        device=device,
        workers=workers,
        log=console.print,
    )
    # Best epoch.
    b = rec["best"]
    # Summary.
    console.print(
        f"Saved {out}: field F1 {b['f1']}, line-item cells {b['item_cell_accuracy']} "
        f"(epoch {b['epoch']}, {rec['device']})"
    )


# Phase 8: web service (the app package ships in the same wheel; FastAPI is the [api] extra)
from app.cli import api_app  # noqa: E402

# `findoc api ...` (web service commands).
app.add_typer(api_app, name="api")
