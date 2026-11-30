"""Validation rules for GST invoices (Phase 7, SRS 10.5 INVOICE_MATH and FORMAT_INVALID).

All rules work on the normalised invoice (:meth:`findoc.recognize.invoice.Invoice.normalized`)
and, like the cheque rules, report what they could not verify instead of guessing.

* ``GSTIN_INVALID`` (vendor, buyer): format, state code and check character
  (:mod:`findoc.recognize.gstin`). A wrong check character means the number was mistyped,
  misread or invented; a fake vendor GSTIN is a classic way to claim input tax credit.
* ``INVOICE_MATH``: every line's quantity x rate = amount; the amounts add up to the subtotal;
  the tax equals the subtotal times a valid GST rate (0, 0.25, 3, 5, 12, 18, 28 %), with CGST =
  SGST; subtotal + tax = total. Differences up to ``TOLERANCE`` (rounding) are allowed;
  severity grows with the relative error. An invoice says most numbers twice (the subtotal is
  also the sum of the lines; the total is also written in words), so a number that disagrees
  while everything else agrees with its other derivation is treated as an **OCR misread** and
  corrected, not reported as fraud. Without that, one misread digit in 40% of clean invoices
  (at 1% character errors) raised a false alarm; see the Phase 7 guide.
* ``TAX_TYPE_MISMATCH``: CGST + SGST must be charged within one state (same first two GSTIN
  digits), IGST between states. The wrong type is a common error and a way to shift tax
  between the centre and the states.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Exact money arithmetic.
from decimal import Decimal

# GSTIN validation.
from findoc.recognize import gstin as gst

# Check result record.
from findoc.types import CheckResult

TOLERANCE = Decimal("1.00")  # rupees: rounding of each line or tax
# The legal GST rates in percent.
GST_RATES = (
    Decimal("0"),
    Decimal("0.25"),
    Decimal("3"),
    Decimal("5"),
    Decimal("12"),
    Decimal("18"),
    Decimal("28"),
)


def _d(v: str | None) -> Decimal | None:
    # Text -> Decimal (None stays None).
    return None if v is None else Decimal(v)


def _severity(diff: Decimal, base: Decimal) -> float:
    """0.5 for a small relative error, rising to 1.0 at 5% or more."""
    # Error relative to the amount.
    rel = float(abs(diff) / max(abs(base), Decimal("1")))
    # Map to 0.5..1.0.
    return round(min(1.0, 0.5 + 10 * rel), 3)


def check_gstins(fields: dict[str, str | None]) -> list[CheckResult]:
    # Results.
    out = []
    # Check vendor and buyer GSTINs.
    for name, who in (("vendor_gstin", "Vendor"), ("buyer_gstin", "Buyer")):
        # The value read.
        raw = fields.get(name)
        # Not on the invoice.
        if raw is None:
            continue
        # Validate (format, state, check digit).
        valid, why = gst.validate(raw)
        # If invalid: valid numbers one known misread away.
        fixes = gst.misread_fixes(raw) if valid is None else []
        # Valid.
        if valid is not None:
            reason, conf = f"{who} GSTIN {raw}: valid.", 0.9
        # Probably a misread: low confidence.
        elif fixes:
            # one OCR confusion away from a valid number: more likely misread than invalid
            reason = (
                f"{who} GSTIN {raw}: {why}; one misread character away from {fixes[0]} "
                "(valid), so probably an OCR error: check the printed number."
            )
            conf = 0.3
        # Really invalid: high confidence.
        else:
            reason, conf = f"{who} GSTIN {raw}: {why}.", 0.9
        # Record the result.
        out.append(
            CheckResult(
                id="GSTIN_INVALID",
                fired=valid is None,
                severity=0.7 if valid is None else 0.0,
                confidence=conf,
                reason=reason,
                evidence={"party": name.split("_")[0], "gstin": raw, "misread_fixes": fixes},
            )
        )
    # GSTIN results.
    return out


# Digit -> digits OCR often confuses it with.
DIGIT_CONFUSIONS = {
    "0": "86",
    "1": "7",
    "2": "7",
    "3": "8",
    "4": "9",
    "5": "6",
    "6": "58",
    "7": "12",
    "8": "3069",
    "9": "48",
}


def _variants(value: Decimal) -> list[Decimal]:
    """``value`` with one digit replaced by a digit OCR commonly confuses it with."""
    # Plain text, e.g. "1250.00".
    s = format(value, "f")
    # Every one-digit swap.
    return [
        Decimal(s[:i] + alt + s[i + 1 :])
        for i, ch in enumerate(s)
        for alt in DIGIT_CONFUSIONS.get(ch, "")
    ]


def _one_confusion_fits(q: Decimal, r: Decimal, a: Decimal) -> bool:
    """Would one commonly confused digit in the quantity, the rate or the amount make
    quantity x rate equal the amount?"""
    # Try fixing one digit in quantity, rate or amount.
    return (
        any(abs(v * r - a) <= TOLERANCE for v in _variants(q))
        or any(abs(q * v - a) <= TOLERANCE for v in _variants(r))
        or any(abs(q * r - v) <= TOLERANCE for v in _variants(a))
    )


def check_math(inv: dict) -> CheckResult:
    """Lines, subtotal, tax and total, using the invoice's redundancy to tell a misread number
    from a wrong one: every amount can be computed two ways, so a number that disagrees while
    everything else agrees with the other way of computing it was misread, and is corrected
    rather than reported (the correction is listed in the evidence)."""
    # Fields and line items.
    f, items = inv["fields"], inv["items"]
    # Real errors.
    problems: list[str] = []
    # Likely OCR mistakes that were corrected.
    misreads: list[str] = []
    # Worst severity so far.
    sev = 0.0
    # Subtotal, total, and total in words.
    sub, total, words = _d(f.get("subtotal")), _d(f.get("total")), _d(f.get("amount_words"))
    # Tax amounts.
    cgst, sgst, igst = _d(f.get("cgst")), _d(f.get("sgst")), _d(f.get("igst"))

    # 1. lines: quantity x rate = amount
    # Line amounts.
    amounts = [_d(it.get("amount")) for it in items]
    # All line amounts read.
    known = None not in amounts and bool(items)
    lines_ok = True  # every line read and self-consistent: only then is their sum evidence
    # For each line:
    for i, it in enumerate(items):
        # quantity, rate, amount.
        q, r, a = _d(it.get("qty")), _d(it.get("rate")), amounts[i]
        # Unreadable or correct: skip.
        if None in (q, r, a) or abs(q * r - a) <= TOLERANCE:
            continue
        # If using qty x rate instead makes the lines add up to the subtotal,
        if known and sub is not None:
            # (sum with this line recomputed)
            with_qr = sum(amounts) - a + q * r
            # then the amount was misread: correct it.
            if abs(with_qr - sub) <= TOLERANCE * len(items):
                misreads.append(
                    f"line {i + 1} amount read {a:,.2f}, quantity x rate {q * r:,.2f} "
                    "fits the subtotal"
                )
                amounts[i] = q * r
                continue
        # One confused digit explains it: a misread, not an error.
        if _one_confusion_fits(q, r, a):
            misreads.append(f"line {i + 1}: one misread digit explains {q} x {r} vs {a:,.2f}")
            lines_ok = False
            continue
        # Otherwise a real error on this line.
        lines_ok = False
        # Report it.
        problems.append(f"line {i + 1}: {q} x {r} = {q * r:,.2f}, not {a:,.2f}")
        # Severity from the size of the error.
        sev = max(sev, _severity(q * r - a, a))

    # 2. tax: CGST = SGST
    # CGST and SGST must be equal halves.
    if cgst is not None and sgst is not None and abs(cgst - sgst) > TOLERANCE:
        # Taxable amount.
        base = sub if sub is not None else (sum(amounts) if known else None)
        # The half that fits, if any.
        fixed = None
        # Find which half fits a legal rate and the total.
        if base:
            # Try each.
            for half in (cgst, sgst):
                # Is it half of base x some GST rate?
                fits_rate = any(abs(base * rt / 200 - half) <= TOLERANCE for rt in GST_RATES)
                # Does base + 2 x half equal the total?
                fits_total = total is None or abs(base + 2 * half - total) <= TOLERANCE
                # Both fit: that one is right.
                if fits_rate and fits_total:
                    fixed = half
        # The other was misread: correct it.
        if fixed is not None:
            misreads.append(f"CGST/SGST read {cgst:,.2f}/{sgst:,.2f}; {fixed:,.2f} fits the rate")
            cgst = sgst = fixed
        # Neither fits: a real error.
        else:
            problems.append(f"CGST {cgst:,.2f} and SGST {sgst:,.2f} differ (they must be equal)")
            sev = max(sev, _severity(cgst - sgst, cgst))
    # Total tax.
    tax = None
    # Sum whichever taxes were read.
    if cgst is not None or sgst is not None or igst is not None:
        tax = sum(x for x in (cgst, sgst, igst) if x is not None)

    # 3. subtotal = sum of lines (only when every line was read and is self-consistent: a row
    # damaged by OCR would otherwise look like a wrong subtotal)
    # Lines don't add up to the subtotal:
    if known and lines_ok and sub is not None and abs(sum(amounts) - sub) > TOLERANCE * len(items):
        # sum of lines,
        s = sum(amounts)
        # if lines + tax = total, the subtotal was misread;
        if tax is not None and total is not None and abs(s + tax - total) <= TOLERANCE:
            misreads.append(f"subtotal read {sub:,.2f}; the lines ({s:,.2f}) fit the total")
            sub = s
        # otherwise a real error.
        else:
            problems.append(f"line amounts add to {s:,.2f}, subtotal says {sub:,.2f}")
            sev = max(sev, _severity(s - sub, sub))

    # 4. tax rate
    # GST rate.
    rate = None
    # Check the tax is a legal rate of the subtotal.
    if tax is not None and sub:
        # Implied percentage.
        implied = tax / sub * 100
        # Nearest legal rate.
        rate = min(GST_RATES, key=lambda r: abs(r - implied))
        # Not close to any legal rate: error.
        if abs(sub * rate / 100 - tax) > TOLERANCE * 2:
            problems.append(f"tax {tax:,.2f} is {implied:.2f}% of the subtotal, not a GST rate")
            sev = max(sev, _severity(sub * rate / 100 - tax, tax))

    # 5. total = subtotal + tax (the amount in words settles a disagreement)
    # Total should be subtotal + tax.
    if None not in (total, sub, tax) and abs(sub + tax - total) > TOLERANCE:
        # What it should be.
        computed = sub + tax
        # The words agree with the computed value: the printed total was misread.
        if words is not None and abs(words - computed) <= TOLERANCE:
            misreads.append(
                f"total read {total:,.2f}; subtotal + tax and the amount in words "
                f"agree on {computed:,.2f}"
            )
        # Otherwise a real error.
        else:
            # Note if the words agree with the printed total.
            why = (
                " (the amount in words agrees with the printed total)"
                if words is not None and abs(words - total) <= TOLERANCE
                else ""
            )
            problems.append(f"subtotal + tax = {computed:,.2f}, total says {total:,.2f}{why}")
            sev = max(sev, _severity(computed - total, total))

    # Could everything be checked?
    verified = sub is not None and total is not None and tax is not None
    # Evidence for the report.
    evidence = {
        "problems": problems,
        "probable_misreads": misreads,
        "gst_rate": str(rate) if rate is not None else None,
    }
    # Errors found: flag.
    if problems:
        return CheckResult(
            id="INVOICE_MATH",
            fired=True,
            severity=sev,
            confidence=0.85,
            reason="Invoice arithmetic does not add up: " + "; ".join(problems) + ".",
            evidence=evidence,
        )
    # Mention corrected misreads.
    note = f" (probable misreads corrected: {'; '.join(misreads)})" if misreads else ""
    # Passed (or could not verify).
    return CheckResult(
        id="INVOICE_MATH" if verified else "INVOICE_UNVERIFIED",
        fired=not verified,
        severity=0.0 if verified else 0.3,
        confidence=0.85 if verified else 1.0,
        reason=(
            f"Lines, subtotal, {rate}% GST and total add up{note}."
            if verified
            else "Could not read the subtotal, tax and total; arithmetic not verified."
        ),
        evidence=evidence,
    )


def check_tax_type(fields: dict[str, str | None]) -> CheckResult | None:
    # Vendor and buyer GSTINs.
    v, b = fields.get("vendor_gstin"), fields.get("buyer_gstin")
    # CGST/SGST charged?
    has_split = fields.get("cgst") is not None or fields.get("sgst") is not None
    # IGST charged?
    has_igst = fields.get("igst") is not None
    if not v or not b or has_split == has_igst:
        return None  # unknown parties, or no tax read (or both: reported by INVOICE_MATH)
    # Same state (first two characters)?
    same = v[:2] == b[:2]
    # Same state needs CGST+SGST; different states need IGST.
    wrong = (same and has_igst) or (not same and has_split)
    # Describe the supply.
    where = (
        f"both in {gst.state_of(v) or v[:2]}"
        if same
        else f"{gst.state_of(v) or v[:2]} to {gst.state_of(b) or b[:2]}"
    )
    # Which tax should apply...
    expected = "CGST + SGST" if same else "IGST"
    # ...and which was charged.
    charged = "IGST" if has_igst else "CGST + SGST"
    # Result.
    return CheckResult(
        id="TAX_TYPE_MISMATCH",
        fired=wrong,
        severity=0.6 if wrong else 0.0,
        confidence=0.9,
        reason=f"Supply {where}: {expected} expected, {charged} charged"
        + (" (wrong tax type)." if wrong else "."),
        evidence={"intra_state": same, "charged": charged},
    )


def run_invoice_rules(inv: dict) -> list[CheckResult]:
    # Normalised fields.
    f = inv["fields"]
    # GSTIN checks.
    out = check_gstins(f)
    # Arithmetic.
    out.append(check_math(inv))
    # Tax type (if decidable).
    tt = check_tax_type(f)
    if tt is not None:
        out.append(tt)
    # All invoice checks.
    return out
