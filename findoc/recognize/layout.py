"""LayoutLMv3 invoice field tagging: training and inference (Phase 7, FR-EXT-04).

    pip install -e ".[layout]"
    findoc invoice train                       # GPU: ~15-25 min; downloads layoutlmv3-base once

**The model.** LayoutLMv3 (Huang et al., 2022) is a transformer pre-trained on millions of
document pages. Each input token carries three things: its **text** (sub-word embedding), its
**position on the page** (the word's box, scaled to 0-1000, embedded per coordinate) and the
page **image** (16x16 patches, embedded like a vision transformer). Self-attention mixes all
three, so "1,29,492.00" can be recognised as an *amount* because of where it sits (right
column, under "Amount") and what it looks like, not only what it says.

**Token classification.** Fine-tuning adds one linear layer that tags each token with a BIO
label: ``B-TOTAL`` = first word of the total, ``I-VENDOR`` = a later word of the vendor name,
``O`` = not a field. Only each word's first sub-word token is scored (the rest get label -100,
ignored by the loss), so predictions map back one per word.

**Speed.** On a CUDA GPU the forward and backward passes run in fp16 mixed precision
(``torch.autocast`` with a ``GradScaler`` that keeps small fp16 gradients from rounding to
zero): about twice as fast on tensor cores and half the memory. Batches are padded only to
their longest invoice (``collate``), not to 512 tokens, and invoices are rendered by
``workers`` background processes so the GPU never waits for the CPU.

**Training data** is generated on the fly from :mod:`findoc.synth.invoice`: a new invoice for
every step, with the page image degraded like a photo (blur, noise, lighting, JPEG) and the
words given OCR-like noise (box jitter and character errors). Validation uses a fixed set of
other invoices and reports field-level F1 of the assembled result
(:func:`findoc.recognize.invoice.assemble`), the same score the rule-based extractor gets.

``base="tiny"`` builds a small randomly initialised LayoutLMv3 with a tokenizer trained on
synthetic invoice text, entirely offline: it exists so tests and machines without internet can
run the whole training and inference path. Its scores are not meant to be compared with the
pre-trained model's.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Check tokenizer constructor arguments (they differ between versions).
import inspect

# Training record.
import json

# Temporary folder for the tiny tokenizer.
import tempfile

# Training time.
import time

# Extractor record.
from dataclasses import dataclass

# Model folder.
from pathlib import Path

# OpenCV: image degradation and colour conversion.
import cv2

# NumPy: arrays and random numbers.
import numpy as np

# Turning labelled words into an invoice, and scoring.
from findoc.recognize.invoice import Invoice, assemble, field_counts, split_phrases, summarise

# Synthetic invoices with per-word labels.
from findoc.synth.invoice import LABELS, Word, render_invoice

# OCR words.
from findoc.types import BBox, OcrWord

# Tags: O, plus B- (begin) and I- (inside) for every field label.
BIO = ["O"] + [f"{p}-{lab}" for lab in LABELS[1:] for p in ("B", "I")]
# Tag -> class number.
LABEL2ID = {lab: i for i, lab in enumerate(BIO)}
# LayoutLMv3 reads at most 512 tokens.
MAX_LEN = 512


def bio_tags(words: list[Word]) -> list[str]:
    """Field labels -> BIO tags: a field's first word is B-, its following words I-. A new
    field starts when the label or the item row changes, or the next word is not right after
    the previous one on the same line."""
    # Tags.
    tags = []
    # Previous labelled word.
    prev = None
    # For each word:
    for w in words:
        # unlabelled: O,
        if w.label == "O":
            tags.append("O")
            prev = None
            continue
        # continues the previous field if same label, row, line and close by,
        same = (
            prev is not None
            and prev.label == w.label
            and prev.row == w.row
            and abs(prev.box[1] - w.box[1]) < 6
            and 0 <= w.box[0] - prev.box[2] < 40
        )
        # I- if it continues, else B-.
        tags.append(("I-" if same else "B-") + w.label)
        # Remember it.
        prev = w
    # Tags.
    return tags


def norm_box(b: BBox | tuple, w: int, h: int) -> list[int]:
    # Box corners.
    x0, y0, x1, y1 = (b.x0, b.y0, b.x1, b.y1) if isinstance(b, BBox) else b
    # Clip to 0..1000.
    clip = lambda v: int(max(0, min(1000, v)))  # noqa: E731
    # LayoutLMv3 wants boxes on a 0-1000 scale.
    return [clip(1000 * x0 / w), clip(1000 * y0 / h), clip(1000 * x1 / w), clip(1000 * y1 / h)]


def degrade(page: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A clean rendered page made to look like a flattened phone capture."""
    # Float copy.
    img = page.astype(np.float32)
    # Size.
    h, w = img.shape[:2]
    # Left-right ramp.
    gx = np.linspace(0, 1, w)[None, :, None]
    # Uneven brightness.
    img *= (0.8 + 0.2 * rng.random()) + 0.15 * (gx - 0.5) * rng.choice([-1, 1])
    # Noise.
    img += rng.normal(0, rng.uniform(1, 5), img.shape)
    # 8-bit.
    img = np.clip(img, 0, 255).astype(np.uint8)
    # Some blur.
    if rng.random() < 0.6:
        img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.3, 1.2)))
    # JPEG compression.
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 95))])
    # Decoded.
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


def noisy_words(words: list[Word], rng: np.random.Generator, cer: float) -> list[OcrWord]:
    """Word-level OCR noise that keeps one output per input word (so labels stay aligned)."""
    # OCR confusion table.
    from findoc.synth.invoice import OCR_CONFUSIONS

    # Noisy words.
    out = []
    # For each word:
    for w in words:
        # swap characters with probability cer,
        text = (
            "".join(OCR_CONFUSIONS.get(ch, ch) if rng.random() < cer else ch for ch in w.text)
            or w.text
        )
        # jitter the box a little,
        j = rng.normal(0, 2.0, 4)
        # jittered box,
        x0, y0, x1, y1 = (w.box[0] + j[0], w.box[1] + j[1], w.box[2] + j[2], w.box[3] + j[3])
        # store.
        out.append(
            OcrWord(
                text=text,
                confidence=1.0,
                bbox=BBox(x0=x0, y0=y0, x1=max(x1, x0 + 1), y1=max(y1, y0 + 1)),
            )
        )
    # Words.
    return out


def synthetic_sample(seed: int) -> tuple[np.ndarray, list[OcrWord], list[str], object]:
    """(degraded page, noisy words, BIO tags, truth) for one synthetic invoice."""
    # Seeded generator.
    rng = np.random.default_rng(seed)
    # 40% of invoices have an arithmetic fraud.
    fraud = None if rng.random() < 0.6 else str(rng.choice(["total", "lineitem", "taxsplit"]))
    # Render.
    page, truth, words = render_invoice(rng, fraud=fraud)
    # OCR error rate: 0%, 1% or 3%.
    cer = float(rng.choice([0.0, 0.0, 0.01, 0.03]))
    # Degraded page, noisy words, tags, truth.
    return degrade(page, rng), noisy_words(words, rng, cer), bio_tags(words), truth


# ------------------------------------------------------------------------------- model I/O


def _tokenizer_from_files(vocab: Path, merges: Path):  # type: ignore[no-untyped-def]  # noqa: ANN202
    # Tokenizer class.
    from transformers import LayoutLMv3TokenizerFast

    # Its constructor parameters.
    params = inspect.signature(LayoutLMv3TokenizerFast.__init__).parameters
    # Old argument names.
    if "vocab_file" in params:  # transformers 4.x
        return LayoutLMv3TokenizerFast(vocab_file=str(vocab), merges_file=str(merges))
    # New argument names.
    return LayoutLMv3TokenizerFast(vocab=str(vocab), merges=str(merges))  # 5.x


def tiny_processor_and_model(seed: int = 0):  # type: ignore[no-untyped-def]  # noqa: ANN201
    """Offline: a byte-level BPE tokenizer trained on synthetic invoice text and a small
    randomly initialised LayoutLMv3 (2 layers, width 64)."""
    # BPE tokenizer trainer.
    from tokenizers import ByteLevelBPETokenizer

    # LayoutLMv3 classes.
    from transformers import (
        LayoutLMv3Config,
        LayoutLMv3ForTokenClassification,
        LayoutLMv3ImageProcessorPil,
        LayoutLMv3Processor,
    )

    # Training text.
    texts = []
    # 60 synthetic invoices.
    for i in range(60):
        _, _, words = render_invoice(np.random.default_rng((seed, 99, i)))
        texts.append(" ".join(w.text for w in words))
    # New tokenizer.
    bpe = ByteLevelBPETokenizer()
    # Learn a 3000-word vocabulary.
    bpe.train_from_iterator(
        texts,
        vocab_size=3000,
        min_frequency=1,
        special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"],
    )
    # Temporary folder.
    d = Path(tempfile.mkdtemp(prefix="findoc_tok_"))
    # Save the vocabulary files.
    bpe.save_model(str(d))
    # Load as a LayoutLMv3 tokenizer.
    tok = _tokenizer_from_files(d / "vocab.json", d / "merges.txt")
    # Processor: image + tokenizer (we supply OCR ourselves).
    proc = LayoutLMv3Processor(LayoutLMv3ImageProcessorPil(apply_ocr=False), tok)
    # A tiny model configuration.
    cfg = LayoutLMv3Config(
        vocab_size=len(tok),
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=128,
        max_position_embeddings=MAX_LEN + 2,
        input_size=224,
        coordinate_size=12,
        shape_size=8,  # 4 x 12 + 2 x 8 = 64 = hidden size
        num_labels=len(BIO),
        id2label=dict(enumerate(BIO)),
        label2id=LABEL2ID,
    )
    # Processor and untrained model.
    return proc, LayoutLMv3ForTokenClassification(cfg)


def pretrained_processor_and_model(base: str):  # type: ignore[no-untyped-def]  # noqa: ANN201
    # LayoutLMv3 classes.
    from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor

    # Pretrained processor (no built-in OCR).
    proc = LayoutLMv3Processor.from_pretrained(base, apply_ocr=False)
    # Pretrained model with a new classification head for our tags.
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        base, num_labels=len(BIO), id2label=dict(enumerate(BIO)), label2id=LABEL2ID
    )
    # Processor and model.
    return proc, model


def encode(proc, image: np.ndarray, words: list[OcrWord], tags: list[str] | None = None):  # type: ignore[no-untyped-def]  # noqa: ANN001, ANN201
    # Pillow image for the processor.
    from PIL import Image

    # Image size.
    h, w = image.shape[:2]
    # Optional labels.
    kwargs = {}
    # Training: add label ids.
    if tags is not None:
        kwargs["word_labels"] = [LABEL2ID[t] for t in tags]
    # Tokenise words, normalise boxes and prepare the image.
    return proc(
        Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
        [wd.text for wd in words],
        boxes=[norm_box(wd.bbox, w, h) for wd in words],
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
        **kwargs,
    )


class SyntheticInvoices:
    """Training data: a new synthetic invoice for every (epoch, index), encoded for the model.
    A module-level class so DataLoader worker processes can receive it (Windows starts workers
    by pickling the dataset)."""

    # Processor, size, seed, epoch.
    def __init__(self, proc, samples: int, seed: int) -> None:  # type: ignore[no-untyped-def]  # noqa: ANN001
        self.proc, self.samples, self.seed, self.epoch = proc, samples, seed, 0

    # Samples per epoch.
    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, i: int) -> dict:
        # A new sample per (seed, epoch, index).
        img, words, tags, _ = synthetic_sample(hash((self.seed, self.epoch, i)) % (2**31))
        # Encode.
        enc = encode(self.proc, img, words, tags)
        # Remove the batch dimension.
        return {k: v[0] for k, v in enc.items()}


def collate(batch: list[dict], pad_id: int) -> dict:
    """Pad a batch only to its longest sequence (not always to 512 tokens): invoices are
    ~250-400 tokens, so fixed padding wasted a third or more of every step."""
    # PyTorch.
    import torch

    # Longest sequence in the batch.
    n = max(len(b["input_ids"]) for b in batch)
    # Padding value per key (labels -100 = ignored by the loss).
    fill = {"input_ids": pad_id, "attention_mask": 0, "labels": -100, "bbox": 0}
    # Batched tensors.
    out: dict = {}
    # For each key:
    for key in batch[0]:
        # images all have the same size: just stack,
        if key == "pixel_values":
            out[key] = torch.stack([b[key] for b in batch])
            continue
        # otherwise pad each sequence to n.
        rows = []
        for b in batch:
            # This sample's tensor.
            t = b[key]
            # Padding needed.
            pad = n - t.shape[0]
            # Pad it.
            if pad:
                shape = (pad, *t.shape[1:])
                t = torch.cat([t, torch.full(shape, fill[key], dtype=t.dtype)])
            # Store.
            rows.append(t)
        # Stack.
        out[key] = torch.stack(rows)
    # Batch.
    return out


def predict_tags(proc, model, image: np.ndarray, words: list[OcrWord]) -> list[str]:  # type: ignore[no-untyped-def]  # noqa: ANN001
    """One BIO tag per word (words beyond the 512-token window get "O")."""
    # PyTorch.
    import torch

    # No words.
    if not words:
        return []
    # Encode.
    enc = encode(proc, image, words)
    # Model's device.
    device = next(model.parameters()).device
    # No gradients; half precision on GPU.
    with (
        torch.no_grad(),
        torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"),
    ):
        # Class scores per token.
        logits = model(**{k: v.to(device) for k, v in enc.items()}).logits[0].float()
    # Best class per token.
    pred = logits.argmax(-1).cpu().numpy()
    # Default O.
    tags = ["O"] * len(words)
    # Words already tagged.
    seen = set()
    # Each word takes the tag of its first token.
    for tok_i, wid in enumerate(enc.word_ids(0)):
        if wid is not None and wid not in seen:
            seen.add(wid)
            tags[wid] = BIO[int(pred[tok_i])]
    # Tags.
    return tags


def tags_to_invoice(words: list[OcrWord], tags: list[str], method: str) -> Invoice:
    # Strip B-/I- and assemble.
    inv = assemble(
        [(w, t.split("-", 1)[1] if t != "O" else "O") for w, t in zip(words, tags, strict=True)]
    )
    # Record how it was extracted.
    inv.method = method
    # Invoice.
    return inv


@dataclass
class LayoutExtractor:
    """A fine-tuned model saved by ``train`` (``findoc invoice train``)."""

    # Folder of the trained model.
    model_dir: Path

    def __post_init__(self) -> None:
        # PyTorch.
        import torch

        # Model classes.
        from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor

        # Load the processor...
        self.proc = LayoutLMv3Processor.from_pretrained(str(self.model_dir))
        # ...and the model...
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(str(self.model_dir))
        # ...on GPU if available, in evaluation mode.
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def extract(self, words: list[OcrWord], image: np.ndarray) -> Invoice:
        # Word boxes.
        words = split_phrases(words)
        # Tag words and assemble.
        return tags_to_invoice(
            words, predict_tags(self.proc, self.model, image, words), "layoutlmv3"
        )


# --------------------------------------------------------------------------------- training


def train(
    out: Path = Path("models/invoice_layoutlmv3"),
    base: str = "microsoft/layoutlmv3-base",
    samples: int = 1500,
    val_samples: int = 60,
    epochs: int = 2,
    batch_size: int = 4,
    lr: float | None = None,
    device: str = "auto",
    seed: int = 0,
    workers: int = -1,
    log=print,  # noqa: ANN001
) -> dict:
    # CPU count.
    import os

    # partial for the collate function.
    from functools import partial

    # PyTorch.
    import torch

    # DataLoader.
    from torch.utils.data import DataLoader

    # Normalised truth.
    from findoc.synth.invoice import truth_normalized

    # Device.
    dev = torch.device(
        "cuda"
        if device == "auto" and torch.cuda.is_available()
        else "cpu"
        if device == "auto"
        else device
    )
    # Tiny offline model or the pretrained base.
    proc, model = (
        tiny_processor_and_model(seed) if base == "tiny" else pretrained_processor_and_model(base)
    )
    # Move to the device.
    model.to(dev)
    # Learning rate.
    lr = lr or (1e-3 if base == "tiny" else 3e-5)

    # Training data.
    ds = SyntheticInvoices(proc, samples, seed)
    # Default workers.
    if workers < 0:  # render invoices in parallel so the GPU is not left waiting
        workers = max(0, min(8, (os.cpu_count() or 2) - 2))
    amp = dev.type == "cuda"  # fp16 mixed precision: ~2x faster on tensor cores, half the memory
    # Loss scaling for half precision.
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    # Padding token.
    pad_id = proc.tokenizer.pad_token_id
    # Fixed validation samples.
    val = [synthetic_sample(10_000_000 + seed * 1000 + i) for i in range(val_samples)]
    # AdamW optimiser.
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    # Total training steps.
    steps = epochs * ((samples + batch_size - 1) // batch_size)
    # One-cycle learning rate.
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(1, steps), pct_start=0.1
    )
    # History and best score.
    history, best = [], -1.0
    # Start timer.
    t0 = time.perf_counter()
    # For each epoch:
    for ep in range(epochs):
        # new samples,
        ds.epoch = ep
        # training mode,
        model.train()
        # losses,
        losses = []
        # batches.
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            collate_fn=partial(collate, pad_id=pad_id),
        )
        # For each batch:
        for batch in loader:
            # forward pass (half precision on GPU) gives the loss,
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                loss = model(**{k: v.to(dev, non_blocking=True) for k, v in batch.items()}).loss
            # clear gradients,
            opt.zero_grad(set_to_none=True)
            # backpropagate,
            scaler.scale(loss).backward()
            # unscale for clipping,
            scaler.unscale_(opt)
            # clip gradients,
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # update weights,
            scaler.step(opt)
            # update the scale,
            scaler.update()
            # update the learning rate,
            sched.step()
            # record.
            losses.append(loss.item())
        # Validate:
        model.eval()
        # scoring counts,
        counts = np.zeros(5)
        # for each validation invoice,
        for img, words, _, truth in val:
            # extract,
            inv = tags_to_invoice(words, predict_tags(proc, model, img, words), "layoutlmv3")
            # compare with the truth.
            counts += field_counts(inv.normalized(), truth_normalized(truth))
        # F1 and cell accuracy.
        score = summarise(counts)
        # Record.
        history.append(
            {
                "epoch": ep + 1,
                "loss": round(float(np.mean(losses)), 4),
                **score,
                "seconds": round(time.perf_counter() - t0, 1),
            }
        )
        # Progress.
        log(
            f"epoch {ep + 1}/{epochs}: loss {history[-1]['loss']}, field F1 {score['f1']}, "
            f"item cells {score['item_cell_accuracy']} ({history[-1]['seconds']:.0f} s so far)"
        )
        # Best so far: save model and processor.
        if score["f1"] + score["item_cell_accuracy"] > best:
            best = score["f1"] + score["item_cell_accuracy"]
            out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(out))
            proc.save_pretrained(str(out))
    # Training record.
    record = {
        "base": base,
        "samples": samples,
        "epochs": epochs,
        "device": str(dev),
        "history": history,
        "best": max(history, key=lambda h: h["f1"] + h["item_cell_accuracy"]),
    }
    # Save it.
    (out / "training.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    # Record.
    return record
