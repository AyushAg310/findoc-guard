"""GSTIN: India's 15-character GST identification number, and its check digit (Phase 7).

    27  AAPFU0939F  1  Z  V
    |   |          |  |  check character (mod-36 checksum of the first 14)
    |   |          |  'Z' by default
    |   |          entity number for this PAN in this state (1-9, then A-Z)
    |   PAN of the business: 5 letters, 4 digits, 1 letter
    state code (01-38, 97 other territory, 99 centre jurisdiction)

**Check digit** (the GSTN algorithm, a Luhn variant in base 36): map each of the first 14
characters to its value in ``0-9A-Z`` (0..35); multiply alternately by 1 and 2 (1 for the first
character); for each product add its base-36 "digits" (``p // 36 + p % 36``); the check value is
``(36 - sum % 36) % 36``. Any single-character typo and most swaps of neighbours change it, so
an invalid check character means the number was mistyped, misread, or made up.

The state code also decides the **tax type**: supplier and buyer in the same state pay
CGST + SGST (half each); different states pay IGST.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Regular expressions for the GSTIN format.
import re

# Base-36 alphabet: each character's value is its position.
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# Format: 2 digits, PAN (5 letters, 4 digits, 1 letter), entity, Z, check character.
GSTIN_RE = re.compile(r"^(\d{2})([A-Z]{5}\d{4}[A-Z])([1-9A-Z])Z([0-9A-Z])$")
# State code -> state name (the first two characters of a GSTIN).
STATES = {
    "01": "Jammu and Kashmir", "02": "Himachal Pradesh", "03": "Punjab", "04": "Chandigarh",
    "05": "Uttarakhand", "06": "Haryana", "07": "Delhi", "08": "Rajasthan", "09": "Uttar Pradesh",
    "10": "Bihar", "11": "Sikkim", "12": "Arunachal Pradesh", "13": "Nagaland", "14": "Manipur",
    "15": "Mizoram", "16": "Tripura", "17": "Meghalaya", "18": "Assam", "19": "West Bengal",
    "20": "Jharkhand", "21": "Odisha", "22": "Chhattisgarh", "23": "Madhya Pradesh",
    "24": "Gujarat", "26": "Dadra and Nagar Haveli and Daman and Diu", "27": "Maharashtra",
    "29": "Karnataka", "30": "Goa", "31": "Lakshadweep", "32": "Kerala", "33": "Tamil Nadu",
    "34": "Puducherry", "35": "Andaman and Nicobar Islands", "36": "Telangana",
    "37": "Andhra Pradesh", "38": "Ladakh", "97": "Other Territory", "99": "Centre Jurisdiction",
}  # fmt: skip
# OCR confusions to undo where the format says a digit or a letter must be
# Q -> 9: in digit places EasyOCR printed Q for 9 every time it printed Q (8 of 8, laptop run)
_TO_DIGIT = str.maketrans({"O": "0", "D": "0", "Q": "9", "I": "1", "L": "1", "S": "5", "B": "8",
                           "Z": "2", "G": "6", "A": "4"})  # fmt: skip
# Digit-looking characters back to letters where a letter is required.
_TO_LETTER = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G", "4": "A"})
# entity number: 1-9 for a business's first nine registrations in a state, letters only after
# that (rare), so a letter that looks like a digit was almost certainly the digit
_ENTITY = str.maketrans({"I": "1", "L": "1", "Z": "2", "S": "5"})
# the 14th character is always Z; EasyOCR often reads "1Z" as "12" (real-OCR evaluation)
_FIXED_Z = str.maketrans({"2": "Z", "7": "Z"})


def check_char(first14: str) -> str:
    """The check character for the first 14 characters of a GSTIN."""
    # Running sum.
    total = 0
    # Each of the first 14 characters...
    for i, ch in enumerate(first14.upper()):
        # ...value times 1 or 2 alternately...
        p = CHARS.index(ch) * (1 if i % 2 == 0 else 2)
        # ...add its two base-36 digits.
        total += p // 36 + p % 36
    # Check character that brings the sum to a multiple of 36.
    return CHARS[(36 - total % 36) % 36]


def clean(text: str) -> str:
    """Upper case, separators removed, and OCR confusions fixed position by position: digits
    where the format requires digits, letters where it requires letters, a digit for a
    digit-like letter in the entity number, and Z in the 14th place (always Z)."""
    # Upper case, no surrounding spaces.
    raw = text.strip().upper()
    # Keep only letters and digits.
    t = re.sub(r"[^0-9A-Z]", "", raw)
    if "@" in raw:  # EasyOCR reads a leading 0 as "@" ("@7..."), or as "@O" ("@OQ..." = "09...")
        t = re.sub(r"[^0-9A-Z]", "", raw.replace("@", "0"))
        # "@O" case: the "@" was extra, so drop it instead.
        if len(t) == 16:
            t = re.sub(r"[^0-9A-Z]", "", raw.replace("@", ""))
    # Wrong length: cannot fix position by position.
    if len(t) != 15:
        return t
    # Fix each part according to what it must contain.
    parts = [
        # State code: digits.
        t[0:2].translate(_TO_DIGIT),
        # PAN letters.
        t[2:7].translate(_TO_LETTER),
        # PAN digits.
        t[7:11].translate(_TO_DIGIT),
        # PAN last letter.
        t[11].translate(_TO_LETTER),
        # Entity number.
        t[12].translate(_ENTITY),
        # Always Z.
        t[13].translate(_FIXED_Z),
        # Check character: left as read.
        t[14],
    ]
    # Reassemble.
    return "".join(parts)


def validate(text: str) -> tuple[str | None, str]:
    """(normalised GSTIN or None, reason). Valid means: format, known state code, check digit."""
    # Normalise and fix OCR confusions first.
    g = clean(text)
    # Wrong format.
    if not GSTIN_RE.match(g):
        return None, f"'{text}' is not in GSTIN format (2 digits, PAN, entity, Z, check)"
    # Unknown state.
    if g[:2] not in STATES:
        return None, f"'{g}': unknown state code {g[:2]}"
    # Compute the correct check character.
    expected = check_char(g[:14])
    # Mismatch: mistyped, misread or invented.
    if g[14] != expected:
        return None, f"'{g}': check character is {g[14]}, should be {expected}"
    # All good.
    return g, "valid"


# What EasyOCR printed -> what the paper probably said, for the confusions it actually made on
# GSTINs in the real-OCR evaluation (Phase 7 guide, section 3.8). Kept deliberately short: the
# longer symmetric table used before also "explained" 27% of genuinely invalid (fraudulent)
# GSTINs as misreads; this one explains 8% of them and all the misreads observed.
CONFUSABLE = {
    "O": "QD0",  # Q and D lose their tail / straight side at low resolution
    "0": "9O",
    "2": "7",
    "5": "3",
    "Z": "2",
}


def misread_fixes(text: str) -> list[str]:
    """Valid GSTINs one known OCR confusion away from ``text`` (empty if ``text`` is valid or
    no single confusion explains it)."""
    # Normalise first.
    g = clean(text)
    # Only for 15-character, invalid GSTINs.
    if len(g) != 15 or validate(g)[0]:
        return []
    # Valid alternatives found.
    out = []
    # Try each position...
    for i, ch in enumerate(g):
        # ...with each known misread for that character.
        for alt in CONFUSABLE.get(ch, ""):
            # Replace one character.
            cand = g[:i] + alt + g[i + 1 :]
            # Keep it if that makes a valid GSTIN.
            if validate(cand)[0] and cand not in out:
                out.append(cand)
    # Possible intended GSTINs.
    return out


def make(state: str, pan: str, entity: str = "1") -> str:
    """A valid GSTIN from its parts (for synthetic data and tests)."""
    # First 14 characters.
    first = f"{state}{pan}{entity}Z"
    # Append the computed check character.
    return first + check_char(first)


def state_of(gstin: str) -> str | None:
    # State name from the first two characters.
    return STATES.get(gstin[:2]) if gstin else None
