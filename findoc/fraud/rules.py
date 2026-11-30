"""Rule-based validation checks for cheques (FR-FRD-01..03, signature presence).

Each rule returns a :class:`~findoc.types.CheckResult` whether or not it fired, so the
report shows what was verified as well as what failed. ``severity`` (how bad if true) and
``confidence`` (how sure we are) feed the Phase 6 risk score.

Rules never guess: if a field couldn't be read, the rule reports it as unverifiable
(``*_UNREADABLE``) instead of passing or failing it.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Dates for validity checks.
from datetime import date

# Exact money arithmetic (no float rounding errors).
from decimal import Decimal

# Adds calendar months correctly (e.g. 30 Nov + 3 months).
from findoc.recognize.parsers import add_months

# Check results and extracted fields.
from findoc.types import CheckResult, ExtractedField

STALE_MONTHS = 3  # RBI: cheques are valid for 3 months from the date of issue
# Words and figures may differ by at most 50 paise.
AMOUNT_TOLERANCE = Decimal("0.50")


def _by_name(fields: list[ExtractedField]) -> dict[str, ExtractedField]:
    # Field name -> field.
    return {f.name: f for f in fields}


def check_amount(fields: dict[str, ExtractedField]) -> CheckResult:
    # The two amount fields.
    words, figures = fields.get("amount_words"), fields.get("amount_figures")
    # Either one missing or unparsed:
    if not words or not figures or words.normalized is None or figures.normalized is None:
        # say which.
        missing = [
            n for n, f in (("words", words), ("figures", figures)) if not f or f.normalized is None
        ]
        # Flag as unreadable (moderate severity: a person should look).
        return CheckResult(
            id="AMOUNT_UNREADABLE",
            fired=True,
            severity=0.4,
            confidence=1.0,
            reason=f"Could not read the amount in {' and '.join(missing)}; verify manually.",
        )
    # Both amounts as exact decimals.
    a, b = Decimal(words.normalized), Decimal(figures.normalized)
    # As sure as the less certain of the two readings.
    conf = round(min(words.confidence, figures.confidence), 4)
    # They disagree: a classic sign of alteration.
    if abs(a - b) > AMOUNT_TOLERANCE:
        # Fully serious; evidence holds both amounts.
        return CheckResult(
            id="AMOUNT_MISMATCH",
            fired=True,
            severity=1.0,
            confidence=conf,
            reason=f"Amount in words ({a:,.2f}) differs from amount in figures ({b:,.2f}).",
            evidence={"words": str(a), "figures": str(b)},
        )
    # They agree: the check passes (not fired).
    return CheckResult(
        id="AMOUNT_MISMATCH",
        fired=False,
        confidence=conf,
        reason=f"Words and figures agree ({b:,.2f}).",
    )


def check_date(fields: dict[str, ExtractedField], today: date) -> CheckResult:
    # The date field.
    f = fields.get("date")
    # Missing or not a real date.
    if not f or f.normalized is None:
        return CheckResult(
            id="DATE_UNREADABLE",
            fired=True,
            severity=0.5,
            confidence=1.0,
            reason="Cheque date is missing or not a valid calendar date.",
        )
    # Parsed date.
    d = date.fromisoformat(f.normalized)
    # Dated in the future.
    if d > today:
        return CheckResult(
            id="DATE_POSTDATED",
            fired=True,
            severity=0.6,
            confidence=f.confidence,
            reason=f"Post-dated cheque: dated {d:%d %b %Y}, cannot be presented before then.",
            evidence={"date": d.isoformat()},
        )
    # Last valid day: 3 months after the date.
    expiry = add_months(d, STALE_MONTHS)
    # Past that: stale.
    if today > expiry:
        # Valid date: passes.
        return CheckResult(
            id="DATE_STALE",
            fired=True,
            severity=0.9,
            confidence=f.confidence,
            reason=f"Stale cheque: dated {d:%d %b %Y}, valid only until {expiry:%d %b %Y}.",
            evidence={"date": d.isoformat(), "valid_until": expiry.isoformat()},
        )
    return CheckResult(
        id="DATE_VALIDITY",
        fired=False,
        confidence=f.confidence,
        reason=f"Dated {d:%d %b %Y}; valid until {expiry:%d %b %Y}.",
    )


def check_formats(fields: dict[str, ExtractedField]) -> list[CheckResult]:
    # One result per format check.
    results = []
    # Format rules are sanity checks (often tripped by a single OCR error), not evidence of
    # fraud on their own, so their severity is low; the risk score (Phase 6) weighs them.
    specs = [
        ("ifsc", "IFSC_INVALID", "IFSC must be 4 letters, '0', then 6 letters/digits.", 0.4),
        ("account_number", "ACCOUNT_INVALID", "Account number must be 9-18 digits.", 0.4),
        ("micr", "MICR_INVALID", "MICR line must have 6+9+6+2 digits.", 0.3),
    ]
    # For each field that has a format rule:
    for name, check_id, rule, severity in specs:
        # the field, if read at all.
        f = fields.get(name)
        if f is None:
            continue
        # The parser only fills `normalized` when the format is valid.
        ok = f.normalized is not None
        # Record pass or fail.
        results.append(
            CheckResult(
                id=check_id,
                fired=not ok,
                severity=severity if not ok else 0.0,
                confidence=f.confidence if ok else 0.8,
                reason=f"{name} '{f.value}' {'is valid' if ok else 'is invalid'}. {rule}",
            )
        )
    return results


def check_signature(fields: dict[str, ExtractedField]) -> CheckResult:
    # Signature field (presence only here; similarity is in signature.py).
    f = fields.get("signature")
    # No field or no ink found.
    absent = f is None or f.value == "absent"
    # Fired when the signature is missing.
    return CheckResult(
        id="SIGNATURE_MISSING",
        fired=absent,
        severity=0.8 if absent else 0.0,
        confidence=f.confidence if f else 1.0,
        reason="No signature found in the signature area."
        if absent
        else "Signature area contains ink (presence only; similarity check in Phase 6).",
    )


def run_cheque_rules(
    fields: list[ExtractedField], today: date | None = None, text_read: bool = True
) -> list[CheckResult]:
    """All Phase 2 cheque rules. Text rules are skipped when OCR didn't run."""
    # Fields by name.
    by_name = _by_name(fields)
    # Signature presence needs no OCR, so it always runs.
    results = [check_signature(by_name)]
    # Text checks only when OCR read the fields.
    if text_read:
        results = [
            check_amount(by_name),
            check_date(by_name, today or date.today()),
            *check_formats(by_name),
            *results,
        ]
    return results
