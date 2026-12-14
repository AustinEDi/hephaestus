"""Table extractor: finds tables in OCR text and checks their arithmetic.

No model. A line is a row when it splits into cells on tabs, `|` or runs of
two or more spaces. Neighbouring rows form a table. The extractor then:

* picks the header (a row of words followed by a row with numbers),
* separates summary rows (Subtotal, VAT, Total, ...) from the item rows,
* checks the arithmetic: qty x price = amount on each row, item amounts add
  up to the subtotal, subtotal + VAT = total.

A failed check is reported as a `problem`, never "fixed": a wrong number on an
invoice is exactly what the reader needs to see. Every table and row carries
the character offsets of its source text.
"""

import re
from decimal import Decimal
from typing import Any, Dict, List, Optional

from hephaestus import normalize

_SPLIT = re.compile(r"\t+|\s*\|\s*|\s{2,}")
_SUMMARY = re.compile(
    r"^(sub\s*-?\s*total|total|grand\s+total|vat|tax|gst|balance|amount\s+due|"
    r"discount|shipping|delivery)\b", re.I)
_TOTAL = re.compile(r"^(grand\s+total|total|amount\s+due|balance)\b", re.I)
_SUBTOTAL = re.compile(r"^sub\s*-?\s*total\b", re.I)
_VAT = re.compile(r"^(vat|tax|gst)\b", re.I)
_ISOLATED_PIPES = re.compile(r"^[\s|+\-=_]+$")
TOLERANCE = Decimal("0.01")
MAX_GAP = 1  # blank lines allowed inside a table


def split_cells(line: str) -> List[str]:
    return [c.strip() for c in _SPLIT.split(line.strip()) if c.strip()]


def is_number(cell: str) -> bool:
    """An amount or a plain count ("5", "R1 450,00", "(12.50)")."""
    return normalize.normalize_amount(cell) is not None


def _value(cell: str) -> Optional[Decimal]:
    text = normalize.normalize_amount(cell)
    return Decimal(text) if text is not None else None


def _lines(text: str) -> List[Dict[str, Any]]:
    out, pos = [], 0
    for raw in text.split("\n"):
        out.append({"start": pos, "end": pos + len(raw), "text": raw})
        pos += len(raw) + 1
    return out


def _is_row(cells: List[str]) -> bool:
    if len(cells) >= 3:
        return True
    # A two-cell line is a row only when it ends in a number (Total   R1 000,00).
    return len(cells) == 2 and is_number(cells[-1])


def _blocks(lines: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    blocks: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    gap = 0
    for line in lines:
        raw = line["text"]
        cells = [] if _ISOLATED_PIPES.match(raw) else split_cells(raw)
        if cells and _is_row(cells):
            current.append({**line, "cells": cells})
            gap = 0
            continue
        if not raw.strip() and current and gap < MAX_GAP:
            gap += 1
            continue
        if current:
            blocks.append(current)
        current, gap = [], 0
    if current:
        blocks.append(current)
    return blocks


def _header_index(rows: List[Dict[str, Any]]) -> Optional[int]:
    """First row that is all words, directly followed by a row with numbers."""
    for i in range(len(rows) - 1):
        cells = rows[i]["cells"]
        if len(cells) >= 3 and not any(is_number(c) for c in cells) \
                and any(is_number(c) for c in rows[i + 1]["cells"]):
            return i
    return None


def _row_out(row: Dict[str, Any]) -> Dict[str, Any]:
    return {"cells": row["cells"], "start": row["start"], "end": row["end"]}


def _check_rows(items: List[Dict[str, Any]],
                problems: List[Dict[str, Any]]) -> None:
    """qty x price = amount where a row ends with three numbers."""
    for row in items:
        nums = [_value(c) for c in row["cells"]]
        tail = [n for n in nums[-3:] if n is not None]
        if len(nums) >= 3 and len(tail) == 3:
            qty, price, amount = tail
            if abs(qty * price - amount) > TOLERANCE:
                problems.append({
                    "kind": "row_arithmetic", "start": row["start"],
                    "end": row["end"],
                    "detail": f"{qty} x {price} is "
                              f"{(qty * price).quantize(TOLERANCE)}, "
                              f"row says {amount}"})
                row["arithmetic_ok"] = False
            else:
                row["arithmetic_ok"] = True


def _summaries(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for row in rows:
        label, amount = row["cells"][0], _value(row["cells"][-1])
        if amount is None:
            continue
        if _SUBTOTAL.match(label):
            out.setdefault("subtotal", amount)
        elif _TOTAL.match(label):
            out["total"] = amount  # the last total wins
        elif _VAT.match(label):
            out.setdefault("vat", amount)
    return out


def _check_totals(items: List[Dict[str, Any]], summary_rows: List[Dict[str, Any]],
                  problems: List[Dict[str, Any]]) -> Dict[str, Any]:
    found = _summaries(summary_rows)
    amounts = [_value(r["cells"][-1]) for r in items]
    if items and all(a is not None for a in amounts):
        added = sum(amounts, Decimal(0))  # type: ignore[arg-type]
        base = found.get("subtotal", found.get("total") if "vat" not in found
                         else None)
        if base is not None and abs(added - base) > TOLERANCE:
            problems.append({
                "kind": "items_sum",
                "detail": f"item amounts add up to {added}, "
                          f"the table says {base}"})
    if "subtotal" in found and "total" in found:
        expected = found["subtotal"] + found.get("vat", Decimal(0))
        if abs(expected - found["total"]) > TOLERANCE:
            problems.append({
                "kind": "total",
                "detail": f"subtotal {found['subtotal']} + VAT "
                          f"{found.get('vat', 0)} is {expected}, "
                          f"total says {found['total']}"})
    return {k: format(v, "f") for k, v in found.items()}


def extract_tables(text: str, min_rows: int = 2) -> List[Dict[str, Any]]:
    tables = []
    for block in _blocks(_lines(text)):
        head = _header_index(block)
        body = block[head + 1:] if head is not None else block
        items = [_row_out(r) for r in body if not _SUMMARY.match(r["cells"][0])]
        summary_rows = [r for r in body if _SUMMARY.match(r["cells"][0])]
        if len(items) < min_rows:
            continue
        width = max(set(len(r["cells"]) for r in items),
                    key=[len(r["cells"]) for r in items].count)
        for row in items:
            row["ragged"] = len(row["cells"]) != width
        problems: List[Dict[str, Any]] = []
        _check_rows(items, problems)
        totals = _check_totals(items, summary_rows, problems)
        tables.append({
            "start": block[0]["start"], "end": block[-1]["end"],
            "header": block[head]["cells"] if head is not None else None,
            "columns": width, "rows": items,
            "summary": [_row_out(r) for r in summary_rows], "totals": totals,
            "problems": problems, "ok": not problems
            and not any(r["ragged"] for r in items),
        })
    return tables


def table_result(text: str, min_rows: int = 2) -> Dict[str, Any]:
    tables = extract_tables(text, min_rows)
    return {"tables": tables, "count": len(tables),
            "problems": sum(len(t["problems"]) for t in tables)}
