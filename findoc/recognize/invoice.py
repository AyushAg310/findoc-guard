"""Invoice field extraction from OCR words (Phase 7, FR-EXT-04).

Input: OCR words with boxes on the flat page. Output: header fields (vendor, GSTINs, invoice
number, date, subtotal, taxes, total) and line items (description, HSN, quantity, rate,
amount), each normalised (``normalize_field``) so values can be checked and exported.

Two extractors share everything except the labelling step:

* ``RuleExtractor`` (always available): keyword anchors and page geometry. Values follow their
  keys on the same line ("Invoice No: GST/2026-27/0457"); amounts are the right-most number on
  a "Sub Total" / "CGST" / "Grand Total" line; GSTINs are found by pattern and assigned to the
  buyer when they sit in the buyer's block; the vendor is the largest text near the top; the
  line-item table starts at a header line naming at least three of Description / HSN / Qty /
  Rate / Amount, its columns are placed under the header words, and rows run until the
  subtotal line.
* LayoutLMv3 (:mod:`findoc.recognize.layout`, trained with ``findoc invoice train``) labels
  every word with a field tag, using the text, the box and the page image together; its labels
  go through the same ``assemble`` step.

``split_phrases`` first breaks OCR phrases into words (EasyOCR returns phrases such as
"Invoice No: GST/2026-27/0457"), dividing the box in proportion to character counts.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Regular expressions for labels and values.
import re

# Sequence type.
from collections.abc import Sequence

# Invoice record.
from dataclasses import dataclass, field

# Invoice dates.
from datetime import date

# GSTIN cleaning and validation.
from findoc.recognize import gstin as gst

# Number parsing and OCR digit fixes.
from findoc.recognize.parsers import DIGIT_FIXES, parse_amount_figures, words_to_amount

# OCR words and boxes.
from findoc.types import BBox, OcrWord

# Fields read once per invoice.
HEADER_FIELDS = (
    "vendor",
    "vendor_gstin",
    "buyer",
    "buyer_gstin",
    "invoice_no",
    "date",
    "subtotal",
    "cgst",
    "sgst",
    "igst",
    "total",
)
# Columns of each line item.
ITEM_FIELDS = ("desc", "hsn", "qty", "rate", "amount")
# LayoutLMv3 label -> field name.
LABEL_TO_FIELD = {
    "VENDOR": "vendor",
    "VENDOR_GSTIN": "vendor_gstin",
    "BUYER": "buyer",
    "BUYER_GSTIN": "buyer_gstin",
    "INV_NO": "invoice_no",
    "DATE": "date",
    "SUBTOTAL": "subtotal",
    "CGST": "cgst",
    "SGST": "sgst",
    "IGST": "igst",
    "TOTAL": "total",
    "ITEM_DESC": "desc",
    "ITEM_HSN": "hsn",
    "ITEM_QTY": "qty",
    "ITEM_RATE": "rate",
    "ITEM_AMOUNT": "amount",
}
# Rough GSTIN shape for finding it in text.
GSTIN_PATTERN = re.compile(r"\b\d{2}[A-Z0-9]{10}[0-9A-Z]Z[0-9A-Z]\b")


# An extracted invoice (raw text, before parsing).
@dataclass
class Invoice:
    fields: dict[str, str] = field(default_factory=dict)  # raw text per header field
    items: list[dict[str, str]] = field(default_factory=list)  # raw text per item column
    # "rules", "labels" or "layoutlmv3".
    method: str = "rules"

    # Parse every field and item cell.
    def normalized(self) -> dict:
        return {
            "fields": {k: normalize_field(k, v) for k, v in self.fields.items()},
            "items": [{k: normalize_field(k, v) for k, v in it.items()} for it in self.items],
        }


# --------------------------------------------------------------------------- normalisation

# Month abbreviation -> number.
MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}


def parse_invoice_date(text: str) -> date | None:
    # Commas to spaces.
    t = text.strip().replace(",", " ")
    # Numeric date like 18/09/2026.
    m = re.search(r"(\d{1,2})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{2,4})", t)
    # Found.
    if m:
        d, mo, y = (int(x) for x in m.groups())
    # Otherwise a written month like "18 Sep 2026".
    else:
        m = re.search(r"(\d{1,2})\s*([A-Za-z]{3,9})\s*(\d{2,4})", t)
        # Neither.
        if not m or m.group(2)[:3].lower() not in MONTHS:
            return None
        # Day, month, year.
        d, mo, y = int(m.group(1)), MONTHS[m.group(2)[:3].lower()], int(m.group(3))
    # Two-digit year -> 20xx.
    y = y + 2000 if y < 100 else y
    # Build the date.
    try:
        return date(y, mo, d)
    # Invalid date.
    except ValueError:
        return None


def parse_money(text: str):  # noqa: ANN201 - Decimal | None
    """An invoice amount. Invoices print paise, so the amount ends in a separator and two digits;
    Indian grouping never ends in a two-digit group (1,29,492.00), so a final ``,dd`` is a
    decimal point misread as a comma. If OCR glued two numbers into one cell, the last counts."""
    # Tokens that contain digits (after fixing look-alikes).
    tokens = [tok for tok in text.split() if any(ch.isdigit() for ch in tok.translate(DIGIT_FIXES))]
    # No number.
    if not tokens:
        return None
    # The last one.
    t = tokens[-1].translate(DIGIT_FIXES)
    # Final ",dd" is really ".dd".
    t = re.sub(r"[,.](\d{2})(/-)?$", r".\1", t)
    # Parse.
    return parse_amount_figures(t)


def normalize_field(name: str, text: str | None) -> str | None:
    """Canonical value of a field, or None if it does not parse."""
    # Missing.
    if text is None:
        return None
    # Trimmed.
    t = text.strip()
    # GSTIN: cleaned, format only.
    if name in ("vendor_gstin", "buyer_gstin"):
        # Clean.
        g = gst.clean(t)
        return g if gst.GSTIN_RE.match(g) else None  # format only: the check is a fraud rule
    # Amount in words -> number.
    if name == "amount_words":
        v = words_to_amount(t).value
        return None if v is None else str(v)
    # Money fields.
    if name in ("subtotal", "cgst", "sgst", "igst", "total", "rate", "amount"):
        v = parse_money(t)
        return None if v is None else str(v)
    # Quantity: whole number if possible.
    if name == "qty":
        # Parse.
        v = parse_amount_figures(t)
        # Not a number.
        if v is None:
            return None
        return str(int(v)) if v == v.to_integral() else str(v.normalize())
    # Date -> ISO.
    if name == "date":
        d = parse_invoice_date(t)
        return d.isoformat() if d else None
    # HSN code: 4-8 digits.
    if name == "hsn":
        digits = re.sub(r"\D", "", t)
        return digits if 4 <= len(digits) <= 8 else None
    # Invoice number: no spaces, upper case.
    if name == "invoice_no":
        return re.sub(r"\s+", "", t).upper() or None
    return re.sub(r"\s+", " ", t).strip().lower() or None  # names


# ------------------------------------------------------------------------------- geometry


def split_phrases(words: list[OcrWord]) -> list[OcrWord]:
    """OCR phrases -> words, each with a share of the phrase box proportional to its length."""
    # Words.
    out = []
    # For each OCR phrase:
    for w in words:
        # its words,
        parts = w.text.split()
        # a single word: keep as is.
        if len(parts) <= 1:
            out.append(w)
            continue
        # Characters including spaces.
        total = sum(len(p) for p in parts) + len(parts) - 1
        # Phrase box left and right.
        x0, x1 = w.bbox.x0, w.bbox.x1
        # Width per character.
        step = (x1 - x0) / max(total, 1)
        # Character position.
        pos = 0
        # Give each word its share of the box.
        for p in parts:
            # Word start.
            a = x0 + pos * step
            # Word with its own box.
            out.append(
                OcrWord(
                    text=p,
                    confidence=w.confidence,
                    bbox=BBox(x0=a, y0=w.bbox.y0, x1=a + len(p) * step, y1=w.bbox.y1),
                )
            )
            # Next word.
            pos += len(p) + 1
    # Words.
    return out


def lines_of(words: list[OcrWord], tol: float = 0.55) -> list[list[OcrWord]]:
    """Group words into text lines (vertical centre within ``tol`` x height), left to right."""
    # Top to bottom.
    items = sorted(words, key=lambda w: (w.bbox.y0 + w.bbox.y1) / 2)
    # Lines.
    lines: list[list[OcrWord]] = []
    # For each word:
    for w in items:
        # vertical centre,
        cy = (w.bbox.y0 + w.bbox.y1) / 2
        # height.
        hgt = max(1.0, w.bbox.y1 - w.bbox.y0)
        # Compare with the current line's average centre.
        if lines:
            ref = lines[-1]
            rcy = sum((v.bbox.y0 + v.bbox.y1) / 2 for v in ref) / len(ref)
            # Close: same line.
            if abs(cy - rcy) < tol * hgt:
                ref.append(w)
                continue
        # New line.
        lines.append([w])
    # Each line left to right.
    return [sorted(ln, key=lambda w: w.bbox.x0) for ln in lines]


def segments(line: list[OcrWord], gap: float = 2.5) -> list[list[OcrWord]]:
    """A text line cut where the gap between words exceeds ``gap`` x text height (columns)."""
    # First segment.
    out = [[line[0]]]
    # For each next word:
    for w in line[1:]:
        # text height,
        h = max(1.0, out[-1][-1].bbox.y1 - out[-1][-1].bbox.y0)
        # a wide gap starts a new segment (column),
        if w.bbox.x0 - out[-1][-1].bbox.x1 > gap * h:
            out.append([w])
        # otherwise continue the segment.
        else:
            out[-1].append(w)
    # Segments.
    return out


def _gstins(line: list[OcrWord]) -> list[str]:
    """GSTIN-shaped strings on a line; OCR may split one across up to three tokens."""
    # Letters/digits of each word.
    toks = [re.sub(r"[^0-9A-Za-z]", "", w.text) for w in line]
    # GSTINs found.
    found = []
    # Join up to 3 tokens starting at i.
    for i in range(len(toks)):
        # Candidate.
        cand = ""
        for j in range(i, min(i + 3, len(toks))):
            # Add the next token.
            cand += toks[j]
            # GSTIN length:
            if len(cand) == 15:
                # clean it,
                g = gst.clean(cand)
                # keep if it has the right shape.
                if GSTIN_PATTERN.match(g) and g not in found:
                    found.append(g)
            # Long enough: stop.
            if len(cand) >= 15:
                break
    # GSTINs.
    return found


def _text(ws: list[OcrWord]) -> str:
    # Words to text.
    return " ".join(w.text for w in ws)


# -------------------------------------------------------------------------------- assembly


def assemble(labelled: list[tuple[OcrWord, str]]) -> Invoice:
    """Words with field labels (``LABEL_TO_FIELD`` keys or "O") -> an Invoice. Header fields:
    the labelled words in reading order (for repeated GSTIN-like fields, the first group). Line
    items: item-labelled words grouped by text line, one row per line with a description or
    amount."""
    # New invoice.
    inv = Invoice(method="labels")
    # Header field -> words.
    header: dict[str, list[OcrWord]] = {}
    # Line-item words with their column.
    item_words: list[tuple[OcrWord, str]] = []
    # Sort labelled words:
    for w, lab in labelled:
        # field name,
        name = LABEL_TO_FIELD.get(lab)
        # "O" (other): ignore,
        if name is None:
            continue
        # item column,
        if name in ITEM_FIELDS:
            item_words.append((w, name))
        # or header field.
        else:
            header.setdefault(name, []).append(w)
    # Header fields:
    for name, ws in header.items():
        # group into lines,
        lines = lines_of(ws)
        # a field is one phrase: keep its first line (a repeated label elsewhere is noise)
        # first line only.
        inv.fields[name] = _text(lines[0])
    # Line items:
    if item_words:
        # one row per text line,
        by_line = lines_of([w for w, _ in item_words])
        # word -> column,
        lab_of = {id(w): n for w, n in item_words}
        # for each row:
        for ln in by_line:
            # column -> words,
            row: dict[str, list[str]] = {}
            # collect,
            for w in ln:
                row.setdefault(lab_of[id(w)], []).append(w.text)
            # keep rows with a description or amount.
            if "desc" in row or "amount" in row:
                inv.items.append({k: " ".join(v) for k, v in row.items()})
    # Invoice.
    return inv


# --------------------------------------------------------------------------------- scoring


def field_counts(pred: dict, truth: dict) -> tuple[int, int, int, int, int]:
    """Scoring against the truth (both normalised): (correct header fields, header fields
    predicted, header fields in the truth, correct line-item cells, line-item cells in the
    truth). Line items are compared row by row in order."""
    # Predicted header fields.
    pf = {k: v for k, v in pred["fields"].items() if k in HEADER_FIELDS}
    # True fields.
    tf = truth["fields"]
    # Correct ones.
    tp = sum(1 for k, v in pf.items() if v is not None and tf.get(k) == v)
    # Predicted (non-empty).
    npred = sum(1 for v in pf.values() if v is not None)
    # Line-item cells.
    cells = ok = 0
    # Compare row by row.
    for i, tr in enumerate(truth["items"]):
        # Predicted row (or empty).
        pr = pred["items"][i] if i < len(pred["items"]) else {}
        # Each true cell...
        for k, v in tr.items():
            # ...counts...
            cells += 1
            # ...and is correct if equal.
            ok += pr.get(k) == v
    # Counts.
    return tp, npred, len(tf), ok, cells


def summarise(counts: Sequence[float]) -> dict:
    # Unpack.
    tp, npred, ntrue, ok, cells = counts
    # Precision and recall.
    p, r = tp / max(npred, 1), tp / max(ntrue, 1)
    # Rounded scores, including F1.
    return {
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(2 * p * r / max(p + r, 1e-9)), 4),
        "item_cell_accuracy": round(float(ok / max(cells, 1)), 4),
    }


# ---------------------------------------------------------------------------- rule-based

# Label patterns for key: value fields.
KEYS = {
    "invoice_no": [r"invoice\s*(no|number|#)", r"bill\s*no", r"inv\.?\s*no"],
    "date": [r"invoice\s*date", r"\bdated?\b"],
    "subtotal": [r"sub\s*-?\s*total", r"taxable\s*(value|amount)", r"total\s*taxable"],
    "cgst": [r"\bcgst\b"],
    "sgst": [r"\bsgst\b|\butgst\b"],
    "igst": [r"\bigst\b"],
    "total": [
        r"grand\s*total",
        r"total\s*amount",
        r"invoice\s*total",
        r"amount\s*payable",
        r"net\s*amount",
    ],
}
# Labels that start the buyer block.
BUYER_KEYS = r"bill\s*to|buyer|receiver|billed\s*to|customer|consignee"
# A number, optionally with Rs, commas, paise and "/-".
NUMBER = re.compile(r"^[₹Rs.]*\d[\d,]*(\.\d{1,2})?/?-?$")
# Undo digits read in place of letters (for matching labels).
LETTER_FOR_DIGIT = str.maketrans({"0": "o", "1": "l", "5": "s", "8": "b", "6": "g", "2": "z"})


def numeric(text: str) -> bool:
    """Looks like a number once typical OCR letter-for-digit confusions are undone, and has
    mostly digits to begin with (so words like 'Sub' do not count)."""
    # No spaces.
    t = text.replace(" ", "")
    # Digit count.
    digits = sum(ch.isdigit() for ch in t)
    # Mostly digits and number-shaped.
    return digits >= max(1, len(t) // 2) and bool(NUMBER.match(t.translate(DIGIT_FIXES)))


def _keytext(text: str) -> str:
    """Lower case with digit-for-letter confusions undone, for matching key words."""
    # Lower case with confusions undone.
    return text.lower().translate(LETTER_FOR_DIGIT)


def _key_match(line: list[OcrWord], pattern: str) -> int | None:
    """Index of the first word after the key phrase on this line, or None."""
    # The line's text...
    text = ""
    # ...and where each word ends in it.
    ends = []
    # Build them.
    for w in line:
        text += (" " if text else "") + w.text.lower()
        ends.append(len(text))
    # Find the label.
    m = re.search(pattern, _keytext(text))
    # Not on this line.
    if not m:
        return None
    # End of the label.
    end = m.end()
    # First word after it.
    for i, e in enumerate(ends):
        if e >= end:
            return i + 1
    # Label at the end of the line.
    return len(line)


def _value_after(line: list[OcrWord], start: int) -> list[OcrWord]:
    """Words after a key, skipping a ':' and stopping at a wide gap (the next column)."""
    # Words after the label, without ':' '-' '#'.
    ws = [w for w in line[start:] if w.text not in (":", "-", "#")]
    # Nothing.
    if not ws:
        return []
    # First word.
    out = [ws[0]]
    # Its height.
    h = max(1.0, ws[0].bbox.y1 - ws[0].bbox.y0)
    # Add words until a wide gap.
    for w in ws[1:]:
        if w.bbox.x0 - out[-1].bbox.x1 > 2.5 * h:
            break
        out.append(w)
    # Value words.
    return out


def amount_in_words_text(words: list[OcrWord]) -> str | None:
    """The total written in words ("Rupees Five Lakh ... Only"): the line after an "Amount in
    words" label, or a line starting with "Rupees". Both extractors add it: the invoice checks
    use it to tell a misread total from a wrong one."""
    # Lines of words.
    lines = lines_of(split_phrases(words))
    # For each line:
    for i, ln in enumerate(lines):
        # lower-case text,
        low = _keytext(_text(ln))
        # "Amount in words" label:
        if re.search(r"amount\s*(chargeable\s*)?in\s*words", low):
            # text after a colon on the same line,
            rest = _text(ln).split(":", 1)[1].strip() if ":" in _text(ln) else ""
            # if there is enough of it, that's it,
            if len(rest.split()) >= 2:
                return rest
            # otherwise the next line.
            if i + 1 < len(lines):
                return _text(lines[i + 1])
        # A line starting with "Rupees".
        if low.startswith("rupees") and len(ln) >= 3:
            return _text(ln)
    # Not found.
    return None


class RuleExtractor:
    def extract(self, words: list[OcrWord]) -> Invoice:
        # Word boxes.
        words = split_phrases(words)
        # Lines.
        lines = lines_of(words)
        # New invoice.
        inv = Invoice(method="rules")
        # Page height (lowest word).
        page_h = max((w.bbox.y1 for w in words), default=1.0)

        # key: value fields and amount lines
        # Line of the subtotal (end of the table).
        sub_line = None
        # For each line:
        for li, ln in enumerate(lines):
            # lower-case text,
            low = _text(ln).lower()
            # try every label,
            for name, pats in KEYS.items():
                # (skip fields already found)
                if name in inv.fields:
                    continue
                # every pattern for it,
                for pat in pats:
                    # where the value starts,
                    start = _key_match(ln, pat)
                    # (not on this line)
                    if start is None:
                        continue
                    # Money: the last number after the label (not in the words line).
                    if name in ("subtotal", "cgst", "sgst", "igst", "total"):
                        # Numbers after the label.
                        nums = [w for w in ln[start:] if numeric(w.text)]
                        # Take the last.
                        if nums and "words" not in low:
                            inv.fields[name] = nums[-1].text
                            # Remember the subtotal line.
                            if name == "subtotal":
                                sub_line = li
                    # Text value: words after the label (dates must parse).
                    else:
                        # Value words.
                        val = _value_after(ln, start)
                        # Store.
                        if val and not (name == "date" and parse_invoice_date(_text(val)) is None):
                            inv.fields[name] = _text(val)
                    # Done with this field.
                    break

        # GSTINs: by pattern; the one in the buyer's block is the buyer's
        # First line of the buyer block.
        buyer_zone_start = None
        for li, ln in enumerate(lines):
            # Found a buyer label.
            if re.search(BUYER_KEYS, _text(ln).lower()):
                buyer_zone_start = li
                break
        for li, ln in enumerate(lines):
            low = _text(ln).lower()
            # On or just below the buyer label: the buyer's GSTIN.
            is_buyer = bool(re.search(BUYER_KEYS, low)) or (
                buyer_zone_start is not None and buyer_zone_start <= li <= buyer_zone_start + 4
            )
            # Each GSTIN on the line:
            for g in _gstins(ln):
                # buyer or vendor,
                key = "buyer_gstin" if is_buyer else "vendor_gstin"
                # already have that one: the other,
                if key in inv.fields:
                    key = "buyer_gstin" if key == "vendor_gstin" else "vendor_gstin"
                # store.
                inv.fields.setdefault(key, g)

        # vendor: the tallest text segment in the top quarter that isn't a title or a label
        # Text segments in the top quarter.
        top = [seg for ln in lines if ln[0].bbox.y0 < 0.25 * page_h for seg in segments(ln)]
        # Words that mark titles and labels.
        skip = r"invoice|gstin|bill|date|no\.|tax|" + BUYER_KEYS
        # Segments without them.
        cands = [seg for seg in top if not re.search(skip, _text(seg).lower())]
        # The tallest text is the vendor's name.
        if cands:
            # Tallest average height.
            best = max(cands, key=lambda seg: sum(w.bbox.y1 - w.bbox.y0 for w in seg) / len(seg))
            # Store.
            inv.fields["vendor"] = _text(best)

        # buyer: after a buyer key on its line, else the next line
        # Buyer name:
        if buyer_zone_start is not None:
            # the buyer label's line,
            ln = lines[buyer_zone_start]
            # where the label ends,
            start = _key_match(ln, BUYER_KEYS)
            # words after it (not a GSTIN),
            after = [
                w
                for w in _value_after(ln, start or len(ln))
                if not GSTIN_PATTERN.match(gst.clean(w.text))
            ]
            # use them,
            if after and "gstin" not in _text(after).lower():
                inv.fields["buyer"] = _text(after)
            # or the next line.
            elif buyer_zone_start + 1 < len(lines):
                # Next line.
                nxt = lines[buyer_zone_start + 1]
                # Store.
                inv.fields["buyer"] = _text(_value_after(nxt, 0))

        # Read the table.
        inv.items = self._table(lines, sub_line)
        # Invoice.
        return inv

    def _table(self, lines: list[list[OcrWord]], end: int | None) -> list[dict[str, str]]:
        """Line items under the table header, up to the subtotal line."""
        # Header row index.
        head = None
        # Find the first line with 3+ column names.
        for i, ln in enumerate(lines):
            # Column names on this line.
            found = {COLUMN_NAMES[k] for k in (_norm(w.text) for w in ln) if k in COLUMN_NAMES}
            # The table header.
            if len(found) >= 3:
                head = i
                break
        # No table.
        if head is None:
            return []
        # Column -> (left, right) of its header word.
        cols: dict[str, tuple[float, float]] = {}
        # Record each column's position.
        for w in lines[head]:
            # Normalised word.
            k = _norm(w.text)
            # A column name.
            if k in COLUMN_NAMES and COLUMN_NAMES[k] not in cols:
                cols[COLUMN_NAMES[k]] = (w.bbox.x0, w.bbox.x1)
        # Number columns.
        numeric_cols = {k: v for k, v in cols.items() if k in ("qty", "rate", "amount")}
        # Text columns, left to right.
        text_cols = sorted(((v[0], k) for k, v in cols.items() if k in ("desc", "hsn")))
        # Stop at subtotal/total.
        stop_re = "|".join(KEYS["subtotal"] + KEYS["total"])
        # Rows.
        rows = []
        # Lines below the header:
        for ln in lines[head + 1 : end if end is not None else len(lines)]:
            # reached the totals: stop,
            if re.search(stop_re, _keytext(_text(ln))):
                break
            # column -> words,
            row: dict[str, list[str]] = {}
            # for each word:
            for w in ln:
                # its centre,
                cx = (w.bbox.x0 + w.bbox.x1) / 2
                # its column.
                name = None
                # Number: nearest right edge (numbers are right-aligned).
                if numeric_cols and numeric(w.text):
                    # numbers are right-aligned under their header: nearest right edge
                    # Nearest numeric column.
                    k, (_, x1) = min(numeric_cols.items(), key=lambda kv: abs(w.bbox.x1 - kv[1][1]))
                    # Close enough.
                    if abs(w.bbox.x1 - x1) < 0.6 * (x1 - min(v[0] for v in cols.values())):
                        name = k
                # Text: the text column to its left.
                if name is None or (name == "qty" and "hsn" in cols and cx < cols["qty"][0] - 20):
                    # text (or the HSN code): the text column whose left edge it follows
                    # Text columns starting left of it.
                    left = [k for x0, k in text_cols if cx >= x0 - 25]
                    # The nearest.
                    name = left[-1] if left else None
                # Add the word.
                if name is not None:
                    row.setdefault(name, []).append(w.text)
            # Keep rows with a numeric amount.
            if any(numeric(t) for t in row.get("amount", [])):
                rows.append({k: " ".join(v) for k, v in row.items()})
        # Line items.
        return rows


# Header word -> column.
COLUMN_NAMES = {
    "description": "desc",
    "item": "desc",
    "particulars": "desc",
    "hsn": "hsn",
    "hsn/sac": "hsn",
    "sac": "hsn",
    "qty": "qty",
    "quantity": "qty",
    "rate": "rate",
    "price": "rate",
    "amount": "amount",
    "value": "amount",
}


def _norm(t: str) -> str:
    # Normalise a header word.
    return _keytext(t).strip(".:")
