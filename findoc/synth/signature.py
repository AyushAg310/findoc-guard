"""Synthetic signers: one person's signature with natural variation, and forgeries of it.

A real signature is a habitual movement: the same sequence of strokes each time, never exactly
the same shape. A ``Signer`` fixes that movement (control points of the main stroke, loops,
flourish, underline, pen width); ``draw`` renders one instance of it with small random changes
(position of each control point, overall size, slant, baseline).

Forgeries, as in the signature-verification literature:

* **random forgery**: someone signs with their own movement (another ``Signer``), not knowing the
  real signature;
* **skilled forgery** (``draw(..., skilled=True)``): the forger copies the real signature's
  shape, but slowly and less fluently: control points vary three times as much, the line has
  tremor, and pen width differs.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# dataclass for the signer description.
from dataclasses import dataclass

# OpenCV: drawing lines.
import cv2

# NumPy: random numbers and curves.
import numpy as np

INK = (110, 35, 20)  # BGR ballpoint


# A person's signing habit, fixed once and reused for every signature.
@dataclass(frozen=True)
class Signer:
    xs: tuple[float, ...]  # control points along the box, fraction of its width
    ys: tuple[float, ...]  # vertical offsets, fraction of its height
    loops: tuple[tuple[float, float, float], ...]  # (position, radius, height) of letter loops
    wiggle: tuple[float, float]  # frequency, amplitude of the stroke's wave
    # Whether this person underlines their signature.
    underline: bool
    # Pen width in pixels.
    width: int

    # Make a new random person.
    @staticmethod
    def random(rng: np.random.Generator) -> Signer:
        # 6 to 9 control points along the main stroke.
        n = int(rng.integers(6, 10))
        # Horizontal positions, left to right.
        xs = np.sort(rng.uniform(0.08, 0.85, n))
        return Signer(
            # Store as tuples so the frozen dataclass stays hashable.
            xs=tuple(float(x) for x in xs),
            # Vertical offsets drawn from a normal distribution.
            ys=tuple(float(y) for y in rng.normal(0, 0.18, n)),
            # 1 to 3 letter loops at random positions.
            loops=tuple(
                (
                    float(rng.uniform(0.1, 0.8)),
                    float(rng.uniform(0.05, 0.12)),
                    float(rng.uniform(-0.2, 0.2)),
                )
                for _ in range(int(rng.integers(1, 4)))
            ),  # fmt: skip
            # A gentle wave along the stroke.
            wiggle=(float(rng.uniform(2.0, 5.0)), float(rng.uniform(0.04, 0.12))),
            # 60% of people underline.
            underline=bool(rng.random() < 0.6),
            # Pen width 2 or 3.
            width=int(rng.integers(2, 4)),
        )

    def draw(
        self,
        img: np.ndarray,
        box: tuple[int, int, int, int],
        rng: np.random.Generator,
        skilled: bool = False,
    ) -> None:
        # Signature box on the cheque.
        x0, y0, x1, y1 = box
        # Box width and height.
        bw, bh = x1 - x0, y1 - y0
        jit = 0.036 if skilled else 0.012  # control-point variation, fraction of the box
        # Each signature is a bit larger or smaller (+-7%).
        scale = rng.uniform(0.93, 1.07)
        # Small random slant.
        slant = rng.normal(0, 0.03)
        # Centre of the signature, slightly varied.
        cx, cy = x0 + bw * rng.uniform(0.47, 0.53), y0 + bh * rng.uniform(0.47, 0.53)

        # Turn box-relative (u, v) into pixels, applying size, slant and position.
        def place(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            # Horizontal position in pixels.
            px = x0 + u * bw
            # Vertical position around the box middle.
            py = y0 + bh / 2 + v * bh
            # Scale around the centre and shear by the slant.
            px, py = cx + (px - cx) * scale + slant * (py - cy), cy + (py - cy) * scale
            # (N, 2) array of points.
            return np.stack([px, py], 1)

        # Jitter each control point a little (more for a forger).
        xs = np.array(self.xs) + rng.normal(0, jit, len(self.xs))
        ys = np.array(self.ys) + rng.normal(0, jit * 1.5, len(self.ys))
        # 260 samples along the stroke for a smooth curve.
        t = np.linspace(0, len(xs) - 1, 260)
        # Horizontal position along the stroke.
        u = np.interp(t, np.arange(len(xs)), xs)
        # Wave frequency and amplitude.
        f, a = self.wiggle
        # Vertical position plus the wave.
        v = np.interp(t, np.arange(len(ys)), ys) + a * np.sin(t * f)
        if skilled:  # slow, hesitant copying: tremor along the line
            v = v + np.convolve(rng.normal(0, 0.012, len(v)), np.ones(5) / 5, mode="same")
        # A forger's pen width differs by one pixel.
        width = self.width + (int(rng.choice([-1, 1])) if skilled else 0)
        # Stroke points in pixels, shaped for polylines.
        pts = place(u, v).astype(np.int32).reshape(-1, 1, 2)
        # Draw the main stroke (anti-aliased).
        cv2.polylines(img, [pts], False, INK, max(1, width), cv2.LINE_AA)
        # Draw each letter loop.
        for pos, r, h in self.loops:
            # Jitter its position.
            pos = pos + rng.normal(0, jit)
            # Angles around the loop.
            ang = np.linspace(0, 2 * np.pi, 60)
            # Ellipse x, drifting slightly to the right as it turns.
            lu = pos + r * 0.5 * np.cos(ang) + 0.02 * ang / np.pi
            # Ellipse y.
            lv = h + r * 1.6 * np.sin(ang) + rng.normal(0, jit)
            # Loop points in pixels.
            lp = place(lu, lv).astype(np.int32).reshape(-1, 1, 2)
            # Draw the loop, slightly thinner.
            cv2.polylines(img, [lp], False, INK, max(1, width - 1), cv2.LINE_AA)
        # Draw the underline below the lowest point.
        if self.underline:
            base = max(self.ys) + 0.28 + rng.normal(0, jit)
            # Start and end of the underline, sloping slightly up.
            p = place(np.array([xs[0], xs[-1] + 0.05]), np.array([base, base - 0.04]))
            # Draw it.
            cv2.line(img, tuple(p[0].astype(int)), tuple(p[1].astype(int)), INK, max(1, width - 1),
                     cv2.LINE_AA)  # fmt: skip
