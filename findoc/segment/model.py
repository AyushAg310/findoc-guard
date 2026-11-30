"""DocSegNet: a small U-Net that predicts "document" vs "background" for every pixel.

A **U-Net** has an encoder that halves the resolution step by step while increasing the number
of channels (learning *what* is in the image), and a decoder that upsamples back to full
resolution (recovering *where*). **Skip connections** concatenate each encoder level with the
decoder level of the same size, so fine detail such as the exact position of the paper edge is
not lost in the bottleneck.

This one is deliberately small (4 levels, 16-128 channels, about 1.2 M parameters, 256x256
input): documents are large, simple shapes, and it must run in a few milliseconds per video
frame on a CPU through OpenCV DNN. Upsampling is bilinear followed by a convolution (instead of
transposed convolutions) to avoid checkerboard artefacts and to keep the ONNX graph simple.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# PyTorch tensors (only needed for training and export).
import torch

# Neural network building blocks (layers, modules).
from torch import nn

# The network sees 256 x 256 images.
INPUT_SIZE = 256


def block(cin: int, cout: int) -> nn.Sequential:
    # The basic U-Net unit: two (3x3 convolution -> batch norm -> ReLU) layers.
    return nn.Sequential(
        # 3x3 convolution from cin to cout channels; padding 1 keeps the size; no bias
        # because batch norm right after has its own shift.
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        # Normalise each channel over the batch: faster, more stable training.
        nn.BatchNorm2d(cout),
        # Non-linearity: keep positives, zero negatives (in place to save memory).
        nn.ReLU(inplace=True),
        # Second 3x3 convolution at the same width.
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class DocSegNet(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (16, 32, 64, 128)) -> None:
        # Initialise the PyTorch module machinery.
        super().__init__()
        # Encoder blocks, one per level.
        self.enc = nn.ModuleList()
        # Input has 3 channels (colour image).
        cin = 3
        # Each level widens the channels: 3 -> 16 -> 32 -> 64 -> 128.
        for w in widths:
            self.enc.append(block(cin, w))
            cin = w
        # 2x2 max pooling halves the resolution between encoder levels.
        self.pool = nn.MaxPool2d(2)
        # The deepest, lowest-resolution block.
        self.bottleneck = block(widths[-1], widths[-1])
        # Double the resolution with bilinear interpolation (no learned weights).
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        # Decoder blocks, one per level.
        self.dec = nn.ModuleList()
        # Decoder goes from the widest level back to the narrowest.
        rev = list(reversed(widths))
        cin = widths[-1]
        for w in rev:
            # Input = upsampled features (cin) concatenated with the skip connection (w).
            self.dec.append(block(cin + w, w))
            cin = w
        # 1x1 convolution: one output channel = one score per pixel.
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder outputs saved for the skip connections.
        skips = []
        for enc in self.enc:
            # Features at this level.
            x = enc(x)
            # Remember them for the decoder.
            skips.append(x)
            # Halve the resolution for the next level.
            x = self.pool(x)
        # Deepest features.
        x = self.bottleneck(x)
        # Decoder: pair each block with the matching encoder level (deepest first).
        for dec, skip in zip(self.dec, reversed(skips), strict=True):
            # Upsample, join with the skip along channels, then convolve.
            x = dec(torch.cat([self.up(x), skip], dim=1))
        return self.head(x)  # logits; sigmoid gives P(document)


def count_parameters(model: nn.Module) -> int:
    # Total number of learnable numbers in the model (about 1.2 million here).
    return sum(p.numel() for p in model.parameters())
