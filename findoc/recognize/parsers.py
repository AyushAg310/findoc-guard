"""Parsers that turn noisy OCR text into validated values (FR-EXT, FR-FRD-01..03).

OCR output is never trusted as-is. Each parser:

1. **Normalises** text (case, spaces, currency symbols).
2. **Repairs common OCR confusions** that depend on the field's type, e.g. the letter ``O``
   read in a numeric field is almost certainly the digit ``0``.
3. **Validates** against the field's format and returns ``None`` when it can't produce a
   trustworthy value, so rules can report "unreadable" instead of comparing garbage.

Amounts use the Indian numbering system: 1,00,000 = one lakh; 1,00,00,000 = one crore.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Days in a month.
import calendar

# Fuzzy matching of misspelt number words.
import difflib

# Regular expressions.
import re

# Parse result record.
from dataclasses import dataclass, field

# Dates.
from datetime import date

# Exact money arithmetic.
from decimal import Decimal, InvalidOperation

# --------------------------------------------------------------------------- numbers -> words

# Words for 0-19 (index = value).
ONES = [
    "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen",
]  # fmt: skip
# Words for 20, 30, ... 90.
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _below_hundred(n: int) -> list[str]:
    # Below 20: one word (none for 0).
    if n < 20:
        return [ONES[n]] if n else []
    # Otherwise tens word plus ones word.
    return [TENS[n // 10]] + ([ONES[n % 10]] if n % 10 else [])


def _below_thousand(n: int) -> list[str]:
    # Words collected.
    words: list[str] = []
    # "x hundred".
    if n >= 100:
        words += [ONES[n // 100], "hundred"]
    # Plus the rest below 100.
    return words + _below_hundred(n % 100)


def number_to_words(n: int) -> str:
    """Indian-system words for a non-negative integer, e.g. 1,25,000 -> 'one lakh twenty five
    thousand'."""
    # No negative amounts.
    if n < 0:
        raise ValueError("negative amounts are not supported")
    # Zero.
    if n == 0:
        return "zero"
    # Words collected.
    words: list[str] = []
    # Crores (10 million).
    crore, rest = divmod(n, 10_000_000)
    # Words for the crore part (may itself be large).
    if crore:
        words += number_to_words(crore).split() + ["crore"]
    # Lakhs (100 thousand).
    lakh, rest = divmod(rest, 100_000)
    # "x lakh".
    if lakh:
        words += _below_hundred(lakh) + ["lakh"]
    # Thousands.
    thousand, rest = divmod(rest, 1000)
    # "x thousand".
    if thousand:
        words += _below_hundred(thousand) + ["thousand"]
    # The rest below 1000.
    words += _below_thousand(rest)
    # Joined.
    return " ".join(words)


def amount_in_words(amount: Decimal | int) -> str:
    """Cheque style: 'Twenty Five Thousand Only' or '... and Fifty Paise Only'."""
    # Round to paise.
    amount = Decimal(amount).quantize(Decimal("0.01"))
    # Whole rupees.
    rupees = int(amount)
    # Paise.
    paise = int((amount - rupees) * 100)
    # Rupees in words, title case.
    text = number_to_words(rupees).title()
    # Add paise if any.
    if paise:
        text += " and " + number_to_words(paise).title() + " Paise"
    # End with "Only".
    return text + " Only"


def indian_grouping(amount: Decimal | int) -> str:
    """12345678 -> '1,23,45,678' (last 3 digits, then groups of 2)."""
    # Round to paise.
    amount = Decimal(amount).quantize(Decimal("0.01"))
    # Split into rupees and paise.
    rupees, paise = divmod(int(amount * 100), 100)
    # Rupee digits.
    s = str(rupees)
    # Last three digits, and the rest.
    head, tail = s[:-3], s[-3:]
    # Two-digit groups.
    groups = []
    # Peel off two digits at a time from the right.
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    # Leftover first group.
    if head:
        groups.insert(0, head)
    # Join with commas.
    text = ",".join([*groups, tail])
    # Add paise if any.
    return f"{text}.{paise:02d}" if paise else text


# --------------------------------------------------------------------------- words -> number

# Word -> value for 1-19 and the tens.
SMALL = {w: i for i, w in enumerate(ONES) if w} | {w: i * 10 for i, w in enumerate(TENS) if w}
# Scale words, including spelling variants.
MULTIPLIERS = {
    "hundred": 100,
    "thousand": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
}
# Words to ignore.
FILLER = {"and", "only", "rupees", "rupee", "rs", "inr"}
# Words marking paise.
PAISE = {"paise", "paisa"}
# Every word an amount may contain.
VOCAB = sorted(set(SMALL) | set(MULTIPLIERS) | FILLER | PAISE)


# Parsed amount with what had to be repaired.
@dataclass
class AmountParse:
    # The amount, or None.
    value: Decimal | None
    # (misread, corrected) pairs.
    corrections: list[tuple[str, str]] = field(default_factory=list)
    # Tokens that could not be matched.
    unknown: list[str] = field(default_factory=list)

    @property
    def confidence(self) -> float:
        """1.0 if every token was an exact dictionary word; lower with each repair."""
        # Nothing parsed.
        if self.value is None:
            return 0.0
        # -0.15 per correction, -0.3 per unknown token.
        penalty = 0.15 * len(self.corrections) + 0.3 * len(self.unknown)
        # Never below 0.
        return max(0.0, 1.0 - penalty)


def _tokens(text: str) -> list[str]:
    # Lower-case letter runs ("twenty-five" -> "twenty", "five").
    return re.findall(r"[a-z]+", text.lower().replace("-", " "))


def _closest(tok: str) -> list[str]:
    """Nearest number word, if close in both spelling and length.

    Two-letter tokens ("to", "of") are never repaired; three-letter tokens only to words at
    most one letter longer ("fve" -> "five", but not "the" -> "three").
    """
    # Too short to repair safely.
    if len(tok) < 3:
        return []
    # Stricter rules for 3-letter tokens.
    max_diff, cutoff = (1, 0.8) if len(tok) == 3 else (2, 0.75)
    # Words of similar length.
    candidates = [w for w in VOCAB if abs(len(w) - len(tok)) <= max_diff]
    # Closest one above the similarity cutoff.
    return difflib.get_close_matches(tok, candidates, n=1, cutoff=cutoff)


def _correct(tokens: list[str]) -> tuple[list[str], list[tuple[str, str]], list[str]]:
    """Snap each token to the closest number word (fixes OCR typos like 'thousnd')."""
    # Results.
    out, corrections, unknown = [], [], []
    # For each token:
    for tok in tokens:
        # a real word: keep.
        if tok in VOCAB:
            out.append(tok)
            continue
        # Otherwise find the closest real word.
        close = _closest(tok)
        # Found: use it and record the repair.
        if close:
            out.append(close[0])
            corrections.append((tok, close[0]))
        elif len(tok) > 1:  # single stray letters are OCR noise, not words
            unknown.append(tok)
    # Corrected tokens, repairs, unknowns.
    return out, corrections, unknown


def _words_value(words: list[str]) -> int | None:
    # Running total, current group, and whether any number word appeared.
    total, current, seen = 0, 0, False
    # Read left to right:
    for w in words:
        # a small number adds to the current group,
        if w in SMALL:
            current += SMALL[w]
            seen = True
        # "hundred" multiplies the current group,
        elif w == "hundred":
            current = max(current, 1) * 100
            seen = True
        # thousand/lakh close the group into the total,
        elif w in ("thousand", "lakh", "lakhs", "lac", "lacs"):
            total += max(current, 1) * MULTIPLIERS[w]
            current, seen = 0, True
        # crore multiplies everything so far.
        elif w in ("crore", "crores"):
            total = (total + max(current, 1)) * MULTIPLIERS[w]
            current, seen = 0, True
    # Total, or None if no number word was seen.
    return total + current if seen else None


def words_to_amount(text: str) -> AmountParse:
    """Parse 'Twenty Five Thousand and Fifty Paise Only' -> Decimal('25000.50')."""
    # Tokens, repaired.
    words, corrections, unknown = _correct(_tokens(text))
    # Non-filler words.
    number_words = [w for w in words if w not in FILLER]
    # Mostly gibberish: not an amount.
    if len(unknown) > len(number_words):  # mostly not an amount at all
        return AmountParse(None, corrections, unknown)
    # Paise part.
    paise = 0
    # "... Fifty Paise":
    if any(w in PAISE for w in words):
        # position of "paise",
        idx = max(i for i, w in enumerate(words) if w in PAISE)
        # walk back over the number words before it,
        start = idx
        while start > 0 and words[start - 1] in SMALL:
            start -= 1
        # their value,
        paise = _words_value(words[start:idx]) or 0
        # and remove them from the rupee part.
        words = words[:start] + words[idx + 1 :]
    # Rupee value.
    rupees = _words_value([w for w in words if w not in FILLER])
    # Nothing at all.
    if rupees is None and not paise:
        return AmountParse(None, corrections, unknown)
    # Rupees plus paise.
    value = Decimal(rupees or 0) + Decimal(paise) / 100
    # Rounded to paise.
    return AmountParse(value.quantize(Decimal("0.01")), corrections, unknown)


# --------------------------------------------------------------------------- figures, dates, ids

# Letters OCR often outputs instead of digits.
DIGIT_FIXES = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1",
                             "|": "1", "i": "1", "S": "5", "s": "5", "B": "8", "Z": "2",
                             "z": "2", "G": "6", "g": "9", "T": "7"})  # fmt: skip
# Digits OCR often outputs instead of letters.
LETTER_FIXES = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G", "4": "A"})


def digits_only(text: str) -> str:
    # Fix look-alikes, then keep only digits.
    return re.sub(r"\D", "", text.translate(DIGIT_FIXES))


def parse_amount_figures(text: str) -> Decimal | None:
    """'Rs. 2,50,000.00/-' -> Decimal('250000.00')."""
    # Remove "Rs", "INR", the rupee sign and "/-".
    t = re.sub(r"(?i)rs\.?|inr|₹|/-", "", text).strip()
    # Fix look-alike letters.
    t = t.translate(DIGIT_FIXES)
    # Keep digits, dots and commas.
    t = re.sub(r"[^\d.,]", "", t).strip(".,")
    # A decimal point is only ever followed by 1-2 digits (paise) at the end. Any other dot is
    # a misread comma: "30,00.189" is 30,00,189, not 3000.189.
    # Split at the last dot.
    head, dot, tail = t.rpartition(".")
    # Real decimal point: keep it.
    if dot and 1 <= len(tail) <= 2 and tail.isdigit():
        t = head.replace(".", "").replace(",", "") + "." + tail
    # Otherwise all dots are misread commas.
    else:
        t = t.replace(".", "").replace(",", "")
    # Nothing left.
    if not t:
        return None
    # Parse.
    try:
        return Decimal(t).quantize(Decimal("0.01"))
    # Not a number.
    except InvalidOperation:
        return None


def parse_cheque_date(text: str) -> date | None:
    """Date boxes 'DDMMYYYY' (separators ignored); 'DDMMYY' assumes 20YY."""
    # Digits only.
    d = digits_only(text)
    # DDMMYY -> DDMM20YY.
    if len(d) == 6:
        d = d[:4] + "20" + d[4:]
    # Wrong length.
    if len(d) != 8:
        return None
    # Build the date (fails for e.g. 31/02).
    try:
        return date(int(d[4:]), int(d[2:4]), int(d[:2]))
    # Not a real date.
    except ValueError:
        return None


def add_months(d: date, months: int) -> date:
    # Months since January of d's year.
    month_index = d.month - 1 + months
    # New year and month.
    year, month = d.year + month_index // 12, month_index % 12 + 1
    # Same day, capped at the month's last day (31 Jan + 1 month -> 28/29 Feb).
    day = min(d.day, calendar.monthrange(year, month)[1])
    # New date.
    return date(year, month, day)


# IFSC format.
IFSC_RE = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")


def normalize_ifsc(text: str) -> str | None:
    """IFSC: 4 letters (bank), '0', 6 alphanumerics (branch), e.g. ARVL0001234."""
    # Upper case, letters/digits only, without the label "IFSC".
    t = re.sub(r"[^A-Za-z0-9]", "", text.upper().replace("IFSC", ""))
    # Wrong length.
    if len(t) != 11:
        return None
    # First 4 must be letters; 5th must be zero.
    t = t[:4].translate(LETTER_FIXES) + t[4].replace("O", "0") + t[5:]
    # Valid or None.
    return t if IFSC_RE.match(t) else None


def normalize_account(text: str) -> str | None:
    """Indian bank account numbers are 9-18 digits."""
    # Digits.
    d = digits_only(text)
    # 9-18 digits or None.
    return d if 9 <= len(d) <= 18 else None


# The MICR line at the bottom of a cheque.
@dataclass
class MicrLine:
    cheque_number: str  # 6 digits
    micr_code: str  # 9 digits: city (3) + bank (3) + branch (3)
    account_id: str  # 6 digits
    transaction_code: str  # 2 digits

    # Printed with spaces between parts.
    def __str__(self) -> str:
        return f"{self.cheque_number} {self.micr_code} {self.account_id} {self.transaction_code}"


def parse_micr(text: str) -> MicrLine | None:
    # Digits.
    d = digits_only(text)
    # Must be 6 + 9 + 6 + 2 digits.
    if len(d) != 23:
        return None
    # Split into its parts.
    return MicrLine(d[:6], d[6:15], d[15:21], d[21:])
