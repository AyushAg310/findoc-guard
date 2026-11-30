"""Synthetic Indian GST tax invoices with exact word boxes and labels (Phase 7).

A GST tax invoice states who sells (vendor, with GSTIN), who buys (buyer, often with GSTIN),
an invoice number and date, line items (description, HSN code, quantity, rate, amount), the
taxable value (subtotal), the tax, and the total. The tax depends on where the parties are:

* same state (the first two GSTIN digits match): **CGST + SGST**, each half the GST rate;
* different states: **IGST** at the full rate.

``render_invoice`` draws one invoice on an A4 page at 150 dpi (1240 x 1754 px) in one of three
layouts (``LAYOUTS``), with varied wording ("Invoice No." / "Bill No." / "Invoice #", "Sub
Total" / "Taxable Value", ...), so an extractor cannot memorise positions or labels. Every word
drawn is recorded with its box and its **label** (``LABELS``; ``O`` = not a field), the ground
truth for training and scoring extractors; line-item words also carry their row number.

``fraud`` plants the errors the Phase 7 checks must catch: ``total`` (grand total off),
``lineitem`` (one amount is not quantity x rate), ``taxsplit`` (IGST on an intra-state sale or
CGST + SGST on an inter-state one), ``gstin`` (vendor GSTIN with a wrong check character).
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Records for words, items and truth.
from dataclasses import asdict, dataclass, field

# Invoice dates.
from datetime import date, timedelta

# Exact money with proper rounding.
from decimal import ROUND_HALF_UP, Decimal

# OpenCV: drawing text and lines.
import cv2

# NumPy: image and random numbers.
import numpy as np

# Valid GSTIN generation.
from findoc.recognize import gstin as gst

PAGE = (1240, 1754)  # A4 at 150 dpi (width, height)
# Per-word labels (what LayoutLMv3 learns to predict).
LABELS = (
    "O", "VENDOR", "VENDOR_GSTIN", "BUYER", "BUYER_GSTIN", "INV_NO", "DATE",
    "ITEM_DESC", "ITEM_HSN", "ITEM_QTY", "ITEM_RATE", "ITEM_AMOUNT",
    "SUBTOTAL", "CGST", "SGST", "IGST", "TOTAL",
)  # fmt: skip
# Three page layouts.
LAYOUTS = ("classic", "banner", "compact")
# Planted frauds: wrong total, wrong line, wrong tax type, invalid GSTIN.
FRAUDS = ("total", "lineitem", "taxsplit", "gstin")
# GST rates used.
GST_RATES = (5, 12, 18, 28)
# Print colour.
INK = (30, 30, 30)

# Fictional vendors...
VENDORS = ["Shree Balaji Traders", "Aravalli Steel Works", "Pink City Handicrafts",
           "Desert Rose Textiles", "Lotus Pharma Distributors", "Sunrise Electricals",
           "Ganesh Agro Industries", "Apex Office Supplies", "Thar Logistics", "Kaveri Foods",
           "Malabar Spices Co", "Deccan Hardware Mart", "Indus Paper Products"]  # fmt: skip
# ...buyers...
BUYERS = ["Mehta Enterprises", "Rao Constructions", "Joshi Medical Store", "Patel Brothers",
          "Iyer and Sons", "Nair Retail", "Gupta General Store", "Verma Auto Parts",
          "Kulkarni Bakers", "Bose Stationers", "Reddy Infra Projects"]  # fmt: skip
# ...and items with HSN codes.
ITEMS = [("Steel Rod 12mm", "7214"), ("Cotton Fabric", "5208"), ("LED Bulb 9W", "8539"),
         ("Copper Wire", "7408"), ("A4 Paper Ream", "4802"), ("Printer Toner", "8443"),
         ("Basmati Rice 25kg", "1006"), ("Turmeric Powder", "0910"), ("Cement Bag 50kg", "2523"),
         ("PVC Pipe 2in", "3917"), ("Office Chair", "9401"), ("Paracetamol 500mg", "3004"),
         ("Ceiling Fan", "8414"), ("Wall Paint 20L", "3209"), ("Laptop Bag", "4202"),
         ("Brass Lamp", "7419"), ("Handloom Saree", "5007"), ("Ball Bearing", "8482")]  # fmt: skip
# States used.
STATE_CODES = ("08", "07", "27", "29", "24", "09", "33", "19", "06", "23")
# A city per state.
CITIES = {
    "08": "Jaipur", "07": "New Delhi", "27": "Mumbai", "29": "Bengaluru", "24": "Ahmedabad",
    "09": "Lucknow", "33": "Chennai", "19": "Kolkata", "06": "Gurugram", "23": "Indore",
}  # fmt: skip


def money(x: Decimal) -> str:
    """Indian grouping with paise: 123456.5 -> '1,23,456.50'."""
    # Round to paise.
    x = Decimal(x).quantize(Decimal("0.01"))
    # Split.
    rupees, paise = divmod(int(abs(x) * 100), 100)
    # Rupee digits.
    s = str(rupees)
    # Last three digits and the rest.
    head, tail = s[:-3], s[-3:]
    # Two-digit groups.
    groups = []
    # Peel off two digits at a time.
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    # Leftover.
    if head:
        groups.insert(0, head)
    # Join with commas, add paise.
    return ("-" if x < 0 else "") + ",".join([*groups, tail]) + f".{paise:02d}"


def r2(x: Decimal) -> Decimal:
    # Round half up to paise.
    return Decimal(x).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


# One word on the page with its box and label.
@dataclass
class Word:
    text: str
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 on the page
    # Field label.
    label: str = "O"
    row: int | None = None  # line-item row, for item words


# One line item.
@dataclass
class Item:
    desc: str
    hsn: str
    qty: int
    rate: str  # Decimal as string
    amount: str


# Everything printed on a synthetic invoice.
@dataclass
class InvoiceTruth:
    # Which layout.
    layout: str
    vendor: str
    vendor_gstin: str
    buyer: str
    buyer_gstin: str
    invoice_no: str
    date: str  # ISO
    items: list[Item]
    # GST rate in percent.
    gst_rate: int
    # Supplier and buyer in the same state?
    intra_state: bool
    subtotal: str
    cgst: str | None
    sgst: str | None
    igst: str | None
    total: str
    # Planted fraud, if any.
    fraud: str | None = None
    fields: dict[str, str] = field(default_factory=dict)  # text as printed, per field

    # As a dict.
    def as_dict(self) -> dict:
        return asdict(self)


class Canvas:
    """Draws text word by word and records each word's box and label."""

    # Blank A4 page, font settings, word list.
    def __init__(self, font: int, scale: float) -> None:
        # White page.
        self.img = np.full((PAGE[1], PAGE[0], 3), 255, np.uint8)
        # Font and size.
        self.font, self.scale = font, scale
        # Drawn words.
        self.words: list[Word] = []

    def size(self, text: str, scale: float | None = None, thick: int = 1) -> tuple[int, int]:
        # Text size.
        (w, h), _ = cv2.getTextSize(text, self.font, scale or self.scale, thick)
        return w, h

    def text(
        self,
        text: str,
        x: int,
        y: int,
        label: str = "O",
        row: int | None = None,
        scale: float | None = None,
        thick: int = 1,
        align: str = "left",
    ) -> int:
        """Draw ``text`` with its baseline at ``y``; returns the x after it. ``align='right'``
        makes ``x`` the right edge."""
        # Size to use.
        s = scale or self.scale
        # Width of a space.
        space = self.size(" ", s, thick)[0]
        # Right-aligned: start further left.
        if align == "right":
            x -= self.size(text, s, thick)[0]
        # Draw word by word:
        for i, wtext in enumerate(text.split()):
            # its size,
            w, h = self.size(wtext, s, thick)
            # draw it,
            cv2.putText(self.img, wtext, (x, y), self.font, s, INK, thick, cv2.LINE_AA)
            # record its box and label,
            self.words.append(Word(wtext, (x, y - h, x + w, y + max(2, h // 4)), label, row))
            # move right.
            x += w + (space if i < len(text.split()) - 1 else 0)
        # End position.
        return x

    def labelled(self, key: str, value: str, x: int, y: int, label: str, gap: int = 12) -> int:
        """'Key: value' with only the value labelled."""
        # Draw the key unlabelled...
        x = self.text(key, x, y)
        # ...then the labelled value.
        return self.text(value, x + gap, y, label)

    def line(self, x0: int, y0: int, x1: int, y1: int, t: int = 1) -> None:
        # Grey line.
        cv2.line(self.img, (x0, y0), (x1, y1), (90, 90, 90), t)

    def box(self, x0: int, y0: int, x1: int, y1: int, t: int = 1) -> None:
        # Grey box.
        cv2.rectangle(self.img, (x0, y0), (x1, y1), (90, 90, 90), t)


def _pan(rng: np.random.Generator) -> str:
    # Letters.
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    # PAN: 3 letters, a holder-type letter,
    p = [str(rng.choice(list(letters))) for _ in range(3)] + [str(rng.choice(list("CFPHT")))]
    # a letter,
    p += [str(rng.choice(list(letters)))]
    # 4 digits and a final letter.
    return (
        "".join(p)
        + "".join(str(d) for d in rng.integers(0, 10, 4))
        + str(rng.choice(list(letters)))
    )


def make_truth(rng: np.random.Generator, layout: str, fraud: str | None) -> InvoiceTruth:
    # Vendor state.
    vs = str(rng.choice(STATE_CODES))
    # Same state 55% of the time.
    intra = rng.random() < 0.55
    # Buyer state.
    bs = vs if intra else str(rng.choice([s for s in STATE_CODES if s != vs]))
    # Valid vendor GSTIN.
    vendor_gstin = gst.make(vs, _pan(rng), str(rng.choice(list("123"))))
    # Fraud: change one character.
    if fraud == "gstin":  # one PAN character changed: format still fine, check digit wrong
        # Position.
        k = int(rng.integers(2, 12))
        # Letter or digit as the format requires.
        pool = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if k in (2, 3, 4, 5, 6, 11) else "0123456789"
        # A different character.
        new = str(rng.choice([ch for ch in pool if ch != vendor_gstin[k]]))
        # Replace.
        vendor_gstin = vendor_gstin[:k] + new + vendor_gstin[k + 1 :]
        # Still valid by chance: change the check character too.
        if gst.validate(vendor_gstin)[0]:  # the change happened to keep the checksum valid
            nxt = gst.CHARS[(gst.CHARS.index(vendor_gstin[14]) + 1) % 36]
            vendor_gstin = vendor_gstin[:14] + nxt
    # Valid buyer GSTIN.
    buyer_gstin = gst.make(bs, _pan(rng), "1")
    # 2 to 7 items.
    n = int(rng.integers(2, 8))
    # Which items.
    picks = rng.choice(len(ITEMS), size=n, replace=False)
    # Line items.
    items = []
    # For each:
    for k in picks:
        # name and HSN,
        desc, hsn = ITEMS[int(k)]
        # quantity,
        qty = int(rng.integers(1, 60))
        # rate,
        rate = r2(Decimal(int(rng.integers(20, 25000))) + Decimal(int(rng.choice([0, 50]))) / 100)
        # amount = qty x rate.
        items.append(Item(desc, hsn, qty, str(rate), str(r2(rate * qty))))
    # Fraud: one amount wrong.
    if fraud == "lineitem":
        j = int(rng.integers(0, n))
        wrong = r2(Decimal(items[j].amount) * Decimal(str(rng.choice([1.1, 0.9, 10]))))
        items[j].amount = str(wrong)
    # Sum of lines.
    subtotal = r2(sum(Decimal(i.amount) for i in items))
    # GST rate.
    rate = int(rng.choice(GST_RATES))
    # Tax type charged (wrong if the fraud is "taxsplit").
    charge_intra = intra if fraud != "taxsplit" else not intra
    # Same state: CGST + SGST halves.
    if charge_intra:
        half = r2(subtotal * Decimal(rate) / 200)
        cgst = sgst = half
        igst = None
        tax = half * 2
    # Different states: IGST.
    else:
        igst = r2(subtotal * Decimal(rate) / 100)
        cgst = sgst = None
        tax = igst
    # Total.
    total = r2(subtotal + tax)
    # Fraud: total off by 100-9000.
    if fraud == "total":
        total = r2(
            total + Decimal(int(rng.choice([1, -1]))) * Decimal(int(rng.integers(100, 9000)))
        )
    # Year.
    year = int(rng.choice([2025, 2026]))
    # Date within the financial year.
    d = date(year, 4, 1) + timedelta(days=int(rng.integers(0, 330)))
    # Financial year start.
    fy_start = d.year if d.month >= 4 else d.year - 1  # Indian financial year: April-March
    # e.g. "2026-27".
    fy = f"{fy_start}-{(fy_start + 1) % 100:02d}"
    # Invoice number prefix.
    prefix = str(rng.choice(["INV", "TI", "GST", "SB"]))
    # e.g. "INV/2026-27/0042".
    inv_no = f"{prefix}/{fy}/{int(rng.integers(1, 9999)):04d}"
    # Everything.
    return InvoiceTruth(
        layout=layout,
        vendor=str(rng.choice(VENDORS)),
        vendor_gstin=vendor_gstin,
        buyer=str(rng.choice(BUYERS)),
        buyer_gstin=buyer_gstin,
        invoice_no=inv_no,
        date=d.isoformat(),
        items=items,
        gst_rate=rate,
        intra_state=intra,
        subtotal=str(subtotal),
        cgst=None if cgst is None else str(cgst),
        sgst=None if sgst is None else str(sgst),
        igst=None if igst is None else str(igst),
        total=str(total),
        fraud=fraud,
    )


def _date_text(d: date, rng: np.random.Generator) -> str:
    # Random date format.
    return d.strftime(str(rng.choice(["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d %b %Y"])))


def render_invoice(
    rng: np.random.Generator, layout: str | None = None, fraud: str | None = None
) -> tuple[np.ndarray, InvoiceTruth, list[Word]]:
    """One synthetic GST invoice: (page image, truth, every word with box and label)."""
    # Layout.
    layout = layout or str(rng.choice(LAYOUTS))
    # Contents.
    t = make_truth(rng, layout, fraud)
    # Font.
    font = int(rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX]))
    # Page.
    c = Canvas(font, float(rng.uniform(0.62, 0.72)))
    # Size.
    w, h = PAGE
    m = int(rng.integers(70, 100))  # margin
    # Date.
    d = date.fromisoformat(t.date)
    # As printed.
    dtext = _date_text(d, rng)
    # Label wording varies.
    inv_key = str(rng.choice(["Invoice No.", "Invoice No:", "Bill No.", "Invoice #"]))
    # Date label.
    date_key = str(rng.choice(["Date:", "Invoice Date:", "Dated:"]))
    # Printed text of these fields.
    t.fields = {"invoice_no": t.invoice_no, "date": dtext}
    # Cities.
    vcity, bcity = CITIES[t.vendor_gstin[:2]], CITIES[t.buyer_gstin[:2]]
    # Subtotal label.
    sub_key = str(rng.choice(["Sub Total", "Taxable Value", "Total Taxable Amount"]))
    # Total label.
    tot_key = str(rng.choice(["Grand Total", "Total Amount", "Invoice Total", "Amount Payable"]))

    # ------------------------------------------------------------------ header and parties
    # Banner: boxed title, vendor left, details box right, buyer below.
    if layout == "banner":
        c.box(m, 60, w - m, 150, 2)
        c.text("TAX INVOICE", w // 2 - c.size("TAX INVOICE", 1.3, 2)[0] // 2, 122, scale=1.3,
               thick=2)  # fmt: skip
        y = 220
        c.text(t.vendor, m, y, "VENDOR", scale=1.0, thick=2)
        c.text(f"Main Road, {vcity}", m, y + 40)
        c.labelled("GSTIN:", t.vendor_gstin, m, y + 80, "VENDOR_GSTIN")
        c.box(w - m - 470, 190, w - m, 330)
        c.labelled(inv_key, t.invoice_no, w - m - 450, 240, "INV_NO")
        c.labelled(date_key, dtext, w - m - 450, 290, "DATE")
        y = 400
        c.text("Bill To:", m, y, thick=2)
        c.text(t.buyer, m, y + 40, "BUYER")
        c.text(f"{bcity}", m, y + 80)
        c.labelled("GSTIN:", t.buyer_gstin, m, y + 120, "BUYER_GSTIN")
        top = 600
    # Compact: vendor top-left, title top-right, details in two columns.
    elif layout == "compact":
        c.text(t.vendor, m, 110, "VENDOR", scale=1.15, thick=2)
        c.text(f"Industrial Area, {vcity}", m, 150)
        c.labelled("GSTIN", t.vendor_gstin, m, 190, "VENDOR_GSTIN")
        c.text("TAX INVOICE", w - m - c.size("TAX INVOICE", 0.9, 2)[0], 110, scale=0.9, thick=2)
        c.line(m, 220, w - m, 220, 2)
        c.labelled(inv_key, t.invoice_no, m, 270, "INV_NO")
        c.labelled(date_key, dtext, w // 2 + 40, 270, "DATE")
        c.labelled("Buyer:", t.buyer, m, 320, "BUYER")
        c.labelled("Buyer GSTIN:", t.buyer_gstin, w // 2 + 40, 320, "BUYER_GSTIN")
        c.line(m, 350, w - m, 350)
        top = 400
    # Classic: title, vendor, details on the right, receiver box.
    else:  # classic
        c.text("TAX INVOICE", m, 100, scale=1.1, thick=2)
        c.text(t.vendor, m, 160, "VENDOR", scale=0.9, thick=2)
        c.text(f"Plot 14, {vcity}", m, 200)
        c.labelled("GSTIN:", t.vendor_gstin, m, 240, "VENDOR_GSTIN")
        x = w - m - 430
        c.labelled(inv_key, t.invoice_no, x, 160, "INV_NO")
        c.labelled(date_key, dtext, x, 200, "DATE")
        c.text(f"Place of Supply: {gst.STATES[t.buyer_gstin[:2]]}", x, 240)
        c.box(m, 290, w - m, 440)
        c.text("Details of Receiver", m + 15, 325, thick=2)
        c.text(t.buyer, m + 15, 365, "BUYER")
        c.labelled("GSTIN:", t.buyer_gstin, m + 15, 405, "BUYER_GSTIN")
        top = 500

    # --------------------------------------------------------------------------- the table
    # Table columns and their x positions (fractions of the width).
    cols = [("S.No", 0.0), ("Description", 0.07), ("HSN", 0.47), ("Qty", 0.58),
            ("Rate", 0.70), ("Amount", 0.86)]  # fmt: skip
    # Table width.
    tw = w - 2 * m
    # Column edges.
    xs = [m + int(f * tw) for _, f in cols] + [w - m]
    # Row height.
    rh = int(rng.integers(44, 54))
    # Compact layout has no grid lines.
    grid = layout != "compact"
    # Top line.
    c.line(m, top, w - m, top)
    # Header: numbers right-aligned, text left-aligned.
    for (name, _), x0, x1 in zip(cols, xs, xs[1:], strict=False):
        if name in ("Qty", "Rate", "Amount"):
            c.text(name, x1 - 10, top + rh - 16, thick=2, align="right")
        else:
            c.text(name, x0 + 8, top + rh - 16, thick=2)
    # Below the header.
    y = top + rh
    c.line(m, y, w - m, y)
    # Label per column.
    labels = ("O", "ITEM_DESC", "ITEM_HSN", "ITEM_QTY", "ITEM_RATE", "ITEM_AMOUNT")
    # Each item row:
    for r, it in enumerate(t.items):
        # its cell texts,
        vals = (str(r + 1), it.desc, it.hsn, str(it.qty), money(Decimal(it.rate)),
                money(Decimal(it.amount)))  # fmt: skip
        # drawn in their columns,
        for k, (val, lab) in enumerate(zip(vals, labels, strict=True)):
            if k >= 3:
                c.text(val, xs[k + 1] - 10, y + rh - 16, lab, row=r, align="right")
            else:
                c.text(val, xs[k] + 8, y + rh - 16, lab, row=r)
        # next row.
        y += rh
        # Row line.
        if grid:
            c.line(m, y, w - m, y)
    # Line under the table.
    if not grid:
        c.line(m, y, w - m, y)
    # Vertical lines.
    if grid:
        for x in xs:
            c.line(x, top, x, y)

    # ---------------------------------------------------------------------------- totals
    # Totals block.
    y += 60
    # Key and value x.
    kx, vx = w - m - 520, w - m - 10
    # Compact: keys at the left margin.
    if layout == "compact":
        kx = m
    # Subtotal...
    rows = [(sub_key, t.subtotal, "SUBTOTAL")]
    # Half rate.
    half = Decimal(t.gst_rate) / 2
    # ...CGST and SGST...
    if t.cgst is not None:
        rows += [(f"CGST @ {half:g}%", t.cgst, "CGST"), (f"SGST @ {half:g}%", t.sgst, "SGST")]
    # ...or IGST...
    else:
        rows += [(f"IGST @ {t.gst_rate}%", t.igst, "IGST")]
    # ...and total.
    rows += [(tot_key, t.total, "TOTAL")]
    # Draw each:
    for key, val, lab in rows:
        # total in bold,
        bold = 2 if lab == "TOTAL" else 1
        # key,
        c.text(key, kx, y, thick=bold)
        # value (sometimes with "Rs."),
        txt = ("Rs. " if lab == "TOTAL" and rng.random() < 0.5 else "") + money(Decimal(val))
        # right-aligned,
        c.text(txt, vx, y, lab if not txt.startswith("Rs.") else "O", thick=bold, align="right")
        # label only the number.
        if txt.startswith("Rs."):  # only the number is the field value
            c.words[-1].label = lab
        # Next row.
        y += 44
    # Printed text of subtotal and total.
    t.fields |= {"subtotal": money(Decimal(t.subtotal)), "total": money(Decimal(t.total))}
    y += 30
    # Amount in words line.
    c.text("Amount in words:", m, y)
    # Number to words.
    from findoc.recognize.parsers import amount_in_words

    # The words.
    c.text("Rupees " + amount_in_words(abs(Decimal(t.total))), m, y + 40, scale=c.scale * 0.9)
    # Signature block.
    c.text(f"For {t.vendor}", w - m - 420, h - 220)
    c.text("Authorised Signatory", w - m - 420, h - 120)
    # Footer.
    c.line(m, h - 80, w - m, h - 80)
    c.text("This is a computer generated invoice.", m, h - 50, scale=0.5)
    # Page, truth, words.
    return c.img, t, c.words


def labels_by_value(words: list[Word]) -> dict[str, str]:
    """Field label -> its words joined (line items excluded), as an extractor should return."""
    # Label -> words.
    out: dict[str, list[str]] = {}
    # Header-field words only.
    for wd in words:
        if wd.label != "O" and wd.row is None:
            out.setdefault(wd.label, []).append(wd.text)
    # Joined.
    return {k: " ".join(v) for k, v in out.items()}


def truth_normalized(t: InvoiceTruth) -> dict:
    """The truth in the extractors' normalised form (see findoc.recognize.invoice)."""
    # Normaliser.
    from findoc.recognize.invoice import normalize_field

    # Truth fields.
    f = {
        "vendor": t.vendor,
        "vendor_gstin": t.vendor_gstin,
        "buyer": t.buyer,
        "buyer_gstin": t.buyer_gstin,
        "invoice_no": t.invoice_no,
        "date": t.date,
        "subtotal": t.subtotal,
        "cgst": t.cgst,
        "sgst": t.sgst,
        "igst": t.igst,
        "total": t.total,
    }
    # Normalised.
    fields = {k: normalize_field(k, v) for k, v in f.items() if v is not None}
    # Date already ISO.
    fields["date"] = t.date
    # Normalised items.
    items = [
        {"desc": normalize_field("desc", i.desc), "hsn": i.hsn, "qty": str(i.qty),
         "rate": i.rate, "amount": i.amount}
        for i in t.items
    ]  # fmt: skip
    # Truth in extractor form.
    return {"fields": fields, "items": items}


# Typical OCR swaps.
OCR_CONFUSIONS = {"0": "O", "O": "0", "1": "l", "l": "1", "5": "S", "S": "5", "8": "B", "B": "8",
                  ",": ".", ".": ",", "2": "Z", "6": "G", "rn": "m"}  # fmt: skip


def simulate_ocr(
    words: list[Word],
    rng: np.random.Generator,
    cer: float = 0.0,
    merge: float = 0.5,
    jitter: float = 2.0,
) -> list:
    """Ground-truth words -> OCR-like output: neighbouring words on a line merged into phrases
    (EasyOCR reads phrases) with probability ``merge``, boxes jittered by ``jitter`` px, and a
    character error rate ``cer`` of typical confusions. Returns (OcrWord list, labels per
    original word) for evaluation; labels refer to the unmerged words."""
    # OCR word types.
    from findoc.types import BBox, OcrWord

    # OCR-like phrases.
    out = []
    # Position.
    i = 0
    # Reading order (line, then x).
    ws = sorted(words, key=lambda w: (round((w.box[1] + w.box[3]) / 2 / 8), w.box[0]))
    # Build phrases:
    while i < len(ws):
        # start with this word,
        group = [ws[i]]
        # merge following words on the same line, close by, with probability `merge`,
        while (i + len(group) < len(ws) and rng.random() < merge
               and abs(ws[i + len(group)].box[1] - group[-1].box[1]) < 6
               and 0 <= ws[i + len(group)].box[0] - group[-1].box[2] < 40):  # fmt: skip
            group.append(ws[i + len(group)])
        # phrase text,
        text = " ".join(g.text for g in group)
        # add character errors,
        if cer > 0:
            # (characters)
            chars = []
            # each character:
            for ch in text:
                # swap or drop with probability cer,
                if ch != " " and rng.random() < cer:
                    chars.append(OCR_CONFUSIONS.get(ch, ch if rng.random() < 0.5 else ""))
                # or keep.
                else:
                    chars.append(ch)
            # New text.
            text = "".join(chars) or group[0].text
        # Phrase box with jitter.
        x0 = min(g.box[0] for g in group) + rng.normal(0, jitter)
        y0 = min(g.box[1] for g in group) + rng.normal(0, jitter)
        x1 = max(g.box[2] for g in group) + rng.normal(0, jitter)
        y1 = max(g.box[3] for g in group) + rng.normal(0, jitter)
        # Box.
        box = BBox(x0=x0, y0=y0, x1=max(x1, x0 + 1), y1=max(y1, y0 + 1))
        # Store.
        out.append(OcrWord(text=text, confidence=1.0 - cer, bbox=box))
        # Next.
        i += len(group)
    # OCR words.
    return out


def invoice_photo(
    seed: int, fraud: str | None = None, blur_sigma: float = 0.0
) -> tuple[np.ndarray, InvoiceTruth, list[Word], np.ndarray]:
    """A phone photo of a synthetic invoice: (photo, truth, words on the page, page -> photo
    homography)."""
    # Photo simulator.
    from findoc.synth.photo import photograph

    # Seeded generator.
    rng = np.random.default_rng(seed)
    # Render.
    page, truth, words = render_invoice(rng, fraud=fraud)
    # Photograph.
    photo, quad = photograph(page, rng, size=(1500, 2000), fill=(0.5, 0.75), blur_sigma=blur_sigma)
    # Page size.
    h, w = page.shape[:2]
    # Page corners.
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    # Photo, truth, words, homography.
    return photo, truth, words, cv2.getPerspectiveTransform(src, quad.astype(np.float32))


def generate_invoices(
    n: int, out_dir, seed: int = 0, fraud_rate: float = 0.4, blur_sigma: float = 0.0
) -> list:  # noqa: ANN001
    """Write ``n`` invoice photos and labels.json (truth, words with labels, homography)."""
    # labels.json.
    import json

    # Paths.
    from pathlib import Path

    # Folder.
    out_dir = Path(out_dir)
    # Create.
    out_dir.mkdir(parents=True, exist_ok=True)
    # Fraud picker.
    picker = np.random.default_rng(seed + 31_337)
    # Labels and paths.
    labels, paths = {}, []
    # For each invoice:
    for i in range(n):
        # maybe a fraud,
        fraud = str(picker.choice(FRAUDS)) if picker.random() < fraud_rate else None
        # photo,
        photo, truth, words, hmat = invoice_photo(seed + i, fraud, blur_sigma)
        # name,
        name = f"invoice_{seed + i:04d}.jpg"
        # save,
        cv2.imwrite(str(out_dir / name), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
        # record truth, homography and labelled words.
        labels[name] = truth.as_dict() | {
            "page_to_photo": hmat.round(6).tolist(),
            "words": [[w.text, list(w.box), w.label, w.row] for w in words],
        }
        paths.append(out_dir / name)
    # Save labels.
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")
    return paths
