"""Train DocSegNet on synthetic samples and export it to ONNX (needs PyTorch).

    findoc segment train --samples 20000 --epochs 12          # GPU: ~15-25 min on an RTX 3050

Training data is generated on the fly (:mod:`findoc.synth.segdata`): every epoch sees new
backgrounds, poses and lighting, so the model cannot memorise images. Validation uses a fixed
set (different seeds) and reports mask **IoU** (intersection over union of predicted and true
document pixels).

Loss = binary cross-entropy + Dice loss. BCE judges every pixel independently; Dice
(1 - 2|P*T| / (|P| + |T|)) judges the overlap of the whole shape, which keeps a small document
from being ignored in favour of a large background.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Training metadata file.
import json

# Training time.
import time

# Result record.
from dataclasses import dataclass

# Output path.
from pathlib import Path

# OpenCV: resizing.
import cv2

# NumPy: arrays.
import numpy as np

# PyTorch: tensors, training.
import torch

# Layers and losses.
from torch import nn

# Batching and data loading in worker processes.
from torch.utils.data import DataLoader, Dataset

# The U-Net.
from findoc.segment.model import INPUT_SIZE, DocSegNet, count_parameters

# Synthetic training images.
from findoc.synth.segdata import document_pool, make_sample


def to_input(img: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """BGR uint8 (any size) -> float32 (3, size, size) in [-0.5, 0.5]. Same as inference."""
    # Resize to 256x256, scale to 0..1, then centre around 0.
    x = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0 - 0.5
    # Channels first (C, H, W), as PyTorch expects.
    return x.transpose(2, 0, 1)


# A dataset that renders a new synthetic image for every index.
class SyntheticDocs(Dataset):
    def __init__(self, n: int, seed: int, pool_seed: int = 0, pool_size: int = 60) -> None:
        # Size, seed, and current epoch (changes the images each epoch).
        self.n, self.seed, self.epoch = n, seed, 0
        # Which document pool to use.
        self.pool_seed, self.pool_size = pool_seed, pool_size
        # Rendered documents, created lazily.
        self.pool: list[np.ndarray] | None = None

    # Number of samples per epoch.
    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pool is None:  # built lazily, once per worker process
            self.pool = document_pool(self.pool_seed, self.pool_size)
        # Generator seeded by (seed, epoch, index): repeatable but different every epoch.
        rng = np.random.default_rng((self.seed, self.epoch, i))
        # Render one sample.
        s = make_sample(rng, self.pool)
        # Mask at network size.
        m = cv2.resize(s.mask, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        # Input tensor and target mask (1 inside the document).
        return torch.from_numpy(to_input(s.image)), torch.from_numpy(
            (m > 127).astype(np.float32)[None]
        )


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Probabilities from logits.
    p = torch.sigmoid(logits)
    # Soft overlap with the target, per image.
    inter = (p * target).sum((1, 2, 3))
    # Dice loss = 1 - 2*overlap / (sum of both), smoothed by +1; averaged over the batch.
    return (1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)).mean()


def iou(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Hard prediction: logit > 0 means probability > 0.5.
    p = (logits > 0).float()
    # Overlap per image.
    inter = (p * target).sum((1, 2, 3))
    # Union per image.
    union = ((p + target) > 0).float().sum((1, 2, 3))
    # IoU = overlap / union.
    return inter / union.clamp(min=1)


# What training returns.
@dataclass
class TrainResult:
    onnx_path: Path
    best_val_iou: float
    history: list[dict]
    parameters: int
    device: str
    seconds: float


def default_workers() -> int:
    """Data-generation processes: CPU cores minus 2 (for the system and the GPU driver), at most 8.

    Every training image is rendered on the CPU (~50-70 ms each), so with too few workers the GPU
    waits: on a 12-core laptop with an RTX 3050, 2 workers gave ~12 min per epoch, 8 workers ~5.
    """
    # CPU count.
    import os

    # Cores minus 2, between 0 and 8.
    return max(0, min(8, (os.cpu_count() or 2) - 2))


def export_onnx(model: nn.Module, path: Path) -> Path:
    # Create the folder.
    path.parent.mkdir(parents=True, exist_ok=True)
    # Export from CPU in evaluation mode (batch norm uses its stored statistics).
    model = model.cpu().eval()
    # An example input defines the graph's shape.
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    # Use the classic exporter on newer PyTorch versions.
    kw = {"dynamo": False} if "dynamo" in torch.onnx.export.__code__.co_varnames else {}
    # Write the ONNX file OpenCV DNN will load.
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        **kw,
    )
    # Path written.
    return path


def train(
    out: Path = Path("models/docseg.onnx"),
    samples: int = 20000,
    val_samples: int = 400,
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 2e-3,
    workers: int = -1,
    device: str = "auto",
    seed: int = 0,
    log=print,  # noqa: ANN001
) -> TrainResult:
    # Automatic number of workers.
    if workers < 0:  # auto: data generation, not the GPU, is the bottleneck (see the guide)
        workers = default_workers()
    # Repeatable weight initialisation.
    torch.manual_seed(seed)
    # GPU if available, else CPU (or as requested).
    dev = torch.device(
        "cuda"
        if device == "auto" and torch.cuda.is_available()
        else ("cpu" if device == "auto" else device)
    )
    # New model on that device.
    model = DocSegNet().to(dev)
    # Training images.
    train_set = SyntheticDocs(samples, seed=seed + 1)
    # Validation images from a different document pool.
    val_set = SyntheticDocs(val_samples, seed=10_000 + seed, pool_seed=999)  # unseen documents
    # Shuffled training batches, rendered in parallel; drop the last partial batch.
    loader = DataLoader(
        train_set,
        batch_size,
        shuffle=True,
        num_workers=workers,
        drop_last=True,
    )
    # Validation batches.
    val_loader = DataLoader(val_set, batch_size, num_workers=workers)
    # AdamW optimiser with light weight decay.
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # One-cycle learning rate: warm up, then decrease.
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader))
    # Per-pixel binary cross-entropy on logits.
    bce = nn.BCEWithLogitsLoss()
    # Best validation IoU, per-epoch history, start time.
    best, history, t0 = -1.0, [], time.time()
    for epoch in range(epochs):
        # Fresh samples every epoch. Workers are started anew for each epoch (no
        # persistent_workers), so they see the new epoch number; persistent workers would keep
        # their own copy of the dataset and replay epoch 0's images forever.
        # New images this epoch.
        train_set.epoch = epoch
        # Training mode.
        model.train()
        # Batch losses.
        losses = []
        # For each batch:
        for x, y in loader:
            # move to the device,
            x, y = x.to(dev), y.to(dev)
            # predict,
            logits = model(x)
            # BCE + Dice loss (Dice helps with the page/background balance),
            loss = bce(logits, y) + dice_loss(logits, y)
            # clear old gradients,
            opt.zero_grad()
            # backpropagate,
            loss.backward()
            # update weights,
            opt.step()
            # update learning rate,
            sched.step()
            # record the loss.
            losses.append(loss.item())
        # Evaluation mode.
        model.eval()
        # No gradients needed for validation.
        with torch.no_grad():
            ious = torch.cat([iou(model(x.to(dev)), y.to(dev)).cpu() for x, y in val_loader])
        # Mean validation IoU.
        val_iou = float(ious.mean())
        # Record this epoch, including the 5th-percentile IoU (the hard cases).
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "val_iou": val_iou,
                "val_iou_p05": float(ious.quantile(0.05)),
            }
        )
        # This epoch's entry.
        h = history[-1]
        # Progress line.
        log(
            f"epoch {epoch + 1}/{epochs}  loss {h['loss']:.4f}  val IoU {val_iou:.4f} "
            f"(5th pct {h['val_iou_p05']:.4f})  {time.time() - t0:.0f}s"
        )
        # Best so far: export it.
        if val_iou > best:
            best = val_iou
            export_onnx(model, out)
            # export_onnx moved it to the CPU; move it back.
            model.to(dev)
    # Metadata saved next to the model.
    meta = {
        "input_size": INPUT_SIZE,
        "normalise": "x/255 - 0.5, BGR",
        "best_val_iou": best,
        "history": history,
        "parameters": count_parameters(model),
        "samples": samples,
        "epochs": epochs,
        "device": str(dev),
    }
    # Write it as docseg.json.
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    # Summary.
    return TrainResult(out, best, history, count_parameters(model), str(dev), time.time() - t0)
