"""Excel export of processed documents (Phase 7, FR-APP-04).

``write_workbook`` turns result JSON files (``findoc process ... --out result.json``) into one
.xlsx workbook that a finance team can filter and sort:

* **Documents**: one row per document: file, type, status, risk score and band, bank or
  vendor, number, date, total, and how many checks fired;
* **Fields**: every extracted field, as read and as validated, with confidence;
* **Line items**: invoice lines (description, HSN, quantity, rate, amount), validated values;
* **Checks**: every check with its result, severity, confidence and reason.

Numbers are written as numbers (not text) so Excel can add them up; the header row is bold and
frozen, and columns are sized to their content.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Reading result JSON files.
import json

# Exact decimal parsing of amounts.
from decimal import Decimal, InvalidOperation

# File paths.
from pathlib import Path

# Workbook layout: sheet name -> column headers.
SHEETS = {
    "Documents": [
        "file",
        "type",
        "status",
        "risk_score",
        "risk_band",
        "bank_or_vendor",
        "number",
        "date",
        "total",
        "checks_fired",
    ],
    "Fields": ["file", "field", "value", "validated", "confidence", "method"],
    "Line items": ["file", "row", "description", "hsn", "qty", "rate", "amount"],
    "Checks": ["file", "check", "fired", "severity", "confidence", "reason"],
}


def _num(v: str | None) -> float | str | None:
    # Empty stays empty.
    if v is None:
        return None
    # Turn "1234.50" into a number Excel can add up...
    try:
        return float(Decimal(str(v)))
    # ...or keep the text if it is not a number.
    except (InvalidOperation, ValueError):
        return v


def rows_for(result: dict) -> dict[str, list[list]]:
    """The rows one result JSON contributes to each sheet."""
    # File name of the processed document.
    name = Path(result.get("source", "")).name
    # Field name -> field record.
    fields = {f["name"]: f for f in result.get("fields", [])}

    # First non-empty value among the given field names (normalised preferred).
    def val(*names: str) -> str | None:
        for n in names:
            f = fields.get(n)
            if f and (f.get("normalized") or f.get("value")):
                return f.get("normalized") or f.get("value")
        return None

    # Checks that found a problem.
    fired = [c for c in result.get("checks", []) if c.get("fired")]
    # Risk block (may be missing).
    risk = result.get("risk") or {}
    # Rows for each sheet.
    out: dict[str, list[list]] = {k: [] for k in SHEETS}
    # One summary row per document.
    out["Documents"].append(
        [
            name,
            result.get("doc_type"),
            result.get("status"),
            result.get("risk_score"),
            risk.get("band"),
            # Bank for cheques, vendor for invoices.
            result.get("template_id") or val("vendor"),
            # Invoice number, or the cheque's MICR line.
            val("invoice_no", "micr"),
            val("date"),
            # Invoice total or cheque amount, as a number.
            _num(val("total", "amount_figures")),
            len(fired),
        ]
    )
    # One row per field read.
    for f in result.get("fields", []):
        out["Fields"].append(
            [
                name,
                f["name"],
                f.get("value"),
                f.get("normalized"),
                f.get("confidence"),
                f.get("method"),
            ]
        )
    # One row per invoice line item.
    for it in result.get("line_items", []):
        # Its parsed values.
        n = it.get("normalized") or {}
        out["Line items"].append(
            [
                name,
                it.get("row"),
                it.get("desc"),
                n.get("hsn"),
                _num(n.get("qty")),
                _num(n.get("rate")),
                _num(n.get("amount")),
            ]
        )
    # One row per check, passed or flagged.
    for c in result.get("checks", []):
        out["Checks"].append(
            [
                name,
                c["id"],
                "FLAG" if c["fired"] else "pass",
                c.get("severity"),
                c.get("confidence"),
                c.get("reason"),
            ]
        )
    # All rows from this document.
    return out


def write_workbook(results: list[dict], path: Path) -> Path:
    # Excel library, imported only when exporting.
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    # New workbook...
    wb = Workbook()
    # ...without its default empty sheet.
    wb.remove(wb.active)
    # Create our sheets in order.
    sheets = {name: wb.create_sheet(name) for name in SHEETS}
    # For each sheet:
    for name, ws in sheets.items():
        # header row,
        ws.append(SHEETS[name])
        # in bold,
        for cell in ws[1]:
            cell.font = Font(bold=True)
        # kept visible while scrolling.
        ws.freeze_panes = "A2"
    # Add every document's rows to the right sheets.
    for r in results:
        for name, rows in rows_for(r).items():
            for row in rows:
                sheets[name].append(row)
    # Set each column's width from its longest value (8 to 60 characters).
    for ws in sheets.values():
        for i, col in enumerate(ws.iter_cols(values_only=True), 1):
            width = max(len(str(v)) if v is not None else 0 for v in col)
            ws.column_dimensions[get_column_letter(i)].width = min(60, max(8, width + 2))
    # Create the folder if needed.
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write the .xlsx file.
    wb.save(path)
    return path


def load_results(paths: list[Path]) -> list[dict]:
    # Read each result JSON file.
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]
