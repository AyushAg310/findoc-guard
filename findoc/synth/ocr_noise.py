"""Simulated OCR: ground-truth text with controlled, realistic character errors.

Used to measure how robust the parsers and rules are to OCR mistakes, independently of any
particular OCR model ("if OCR gets 5% of characters wrong, do we still catch an amount
mismatch?"). Real-OCR results come from running the same evaluation with EasyOCR.

Errors follow typical OCR confusions: visually similar substitutions (0/O, 1/l/I, 5/S, 8/B,
rn/m, e/c), deletions, and spurious spaces. ``cer`` is the per-character error probability
(Character Error Rate).
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# NumPy: random number generator.
import numpy as np

# Character -> the character OCR typically mistakes it for (looks similar).
CONFUSIONS = {
    "0": "O", "O": "0", "o": "0", "1": "l", "l": "1", "I": "1", "5": "S", "S": "5", "8": "B",
    "B": "8", "2": "Z", "6": "G", "e": "c", "c": "e", "a": "o", "n": "m", "m": "n", "u": "v",
    "h": "b", "i": "l", "t": "f", "r": "n",
}  # fmt: skip
# With a digits-only allowlist the recogniser must output a digit, so confusions are
# between similar-looking digits instead of digit/letter pairs.
DIGIT_CONFUSIONS = {
    "0": "8", "8": "0", "1": "7", "7": "1", "3": "8", "5": "6", "6": "5", "2": "7", "9": "4",
    "4": "9",
}  # fmt: skip


def corrupt(text: str, cer: float, rng: np.random.Generator, allowlist: str | None = None) -> str:
    # Digits-only field (e.g. account number) if the allowlist has no letters.
    digits_only = allowlist is not None and not any(c.isalpha() for c in allowlist)
    # Choose which confusion table applies.
    table = DIGIT_CONFUSIONS if digits_only else CONFUSIONS
    # Output characters.
    out = []
    for ch in text:
        # One random number decides what happens to this character.
        r = rng.random()
        # Most of the time (probability 1 - cer) the character is read correctly.
        if r >= cer:
            out.append(ch)
        elif r < cer * 0.6:  # substitution
            # 60% of errors: swap for a look-alike (or keep it if it has none).
            out.append(table.get(ch, ch))
        elif r < cer * 0.85:  # deletion
            # 25% of errors: the character is dropped.
            continue
        else:  # spurious space
            # 15% of errors: an extra space appears after the character.
            out.extend([ch, " "])
    # Join back into a string.
    return "".join(out)


class OracleOcr:
    """Implements ``read_field``: returns the true text for a field, corrupted at ``cer``."""

    # Shown in reports where a real OCR would show "cpu" or "cuda".
    device = "simulated"

    def __init__(self, truth_fields: dict[str, str], cer: float = 0.0, seed: int = 0) -> None:
        # Field name -> true text.
        self.truth = truth_fields
        # Character error rate to simulate.
        self.cer = cer
        # Seeded generator so runs are repeatable.
        self.rng = np.random.default_rng(seed)

    def read_field(self, name: str, img: np.ndarray, allowlist: str | None) -> tuple[str, float]:
        # Ignore the image; take the true text and add OCR-like errors.
        text = corrupt(self.truth.get(name, ""), self.cer, self.rng, allowlist)
        # Like a real OCR with an allowlist, drop characters that are not allowed.
        if allowlist:
            text = "".join(c for c in text if c in allowlist or c.isspace())
        # Confidence falls as the error rate rises (1.0 at no errors, 0 at 33%).
        return text, max(0.0, 1.0 - 3 * self.cer)

    def read_line(self, img: np.ndarray, allowlist: str | None = None) -> tuple[str, float]:
        # Only named fields have ground truth, so free reading is not supported.
        raise NotImplementedError("OracleOcr only reads named fields")

    def read(self, img: np.ndarray) -> list:
        # Full-page reading returns nothing in simulation.
        return []
