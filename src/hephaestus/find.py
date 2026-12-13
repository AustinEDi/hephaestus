"""Finder: locate dates, amounts, emails, phone numbers, IDs, VAT numbers and
invoice numbers in text, with their exact positions. Plain regexes, no model.

    for m in find("Invoice INV-20431 dated 3 Nov 2026, total R4 310,55"):
        print(m.kind, m.text, m.value, m.start, m.end)

    invoice_no  INV-20431   INV-20431
    date        3 Nov 2026  2026-11-03
    amount      R4 310,55   4310.55

These are candidates, not answers: the finder says "this looks like a date at
this place", never "this is the invoice date". Deciding which candidate is the
right one is the job of the later extract task, which also uses the finder to
check that a value a model returned really occurs in the document.

Every hit has `text` (exactly as written, text == source[start:end]) and `value`
(the normalized form, from normalize.py). A candidate that cannot be normalized
is dropped, so "13/13/2026" is not a date. Different kinds may overlap.

Amounts need a currency mark (R or ZAR) or exactly two decimals; a bare "5" or
"2026" is never an amount. VAT and invoice numbers are only found after their
label ("VAT No", "Invoice", "Quote", "PO", ...). Bank account numbers and card
numbers are not findable here on purpose; the redactor handles those.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, List, Optional

from hephaestus import normalize, patterns

KINDS = ("date", "amount", "email", "phone", "sa_id", "vat", "invoice_no")


@dataclass(frozen=True)
class Match:
    kind: str
    text: str
    start: int
    end: int
    value: Optional[str]


_AMOUNT = re.compile(
    r"(?<![\w.,])(?:"
    r"(?:ZAR|R) ?-?\d{1,3}(?:[  ,.]\d{3})*(?:[.,]\d{1,2})?"
    r"|(?:ZAR|R) ?-?\d+(?:[.,]\d{1,2})?"
    r"|-?\d{1,3}(?:[  ,.]\d{3})*[.,]\d{2}"
    r"|-?\d+[.,]\d{2}"
    r")(?!\d|[.,]\d)"
)

_DATE = re.compile(
    r"(?<![\w/.-])(?:"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.](?:\d{4}|\d{2})"
    r"|\d{1,2}(?:st|nd|rd|th)?[ -][A-Za-z]{3,9}\.?,?[ -]\d{2,4}"
    r"|[A-Za-z]{3,9}\.? \d{1,2}(?:st|nd|rd|th)?,? \d{4}"
    r")(?![\w/-]|\.\d)"
)

_VAT = re.compile(r"(?i)\bvat\b[^\d\n]{0,25}(?P<number>4(?: ?\d){9})(?!\d)")

_INVOICE_NO = re.compile(
    r"(?i)\b(?:tax\s+invoice|invoice|inv|quotation|quote|credit\s+note"
    r"|statement|purchase\s+order|order|po)\b"
    r"\.?\s*(?:no|nr|num|number|#)?\.?\s*[:#-]?\s*"
    r"(?P<number>(?=[A-Za-z0-9/_.\-]*\d)[A-Za-z0-9][A-Za-z0-9/_.\-]{1,24})"
)


def _emails(text: str, day_first: bool) -> Iterator[Match]:
    for m in patterns.EMAIL.finditer(text):
        yield Match("email", m.group(), m.start(), m.end(), m.group().lower())


def _phones(text: str, day_first: bool) -> Iterator[Match]:
    for m in patterns.PHONE.finditer(text):
        value = normalize.normalize_phone(m.group())
        if value is not None:
            yield Match("phone", m.group(), m.start(), m.end(), value)


def _sa_ids(text: str, day_first: bool) -> Iterator[Match]:
    for m in patterns.SA_ID.finditer(text):
        digits = m.group().replace(" ", "")
        if patterns.sa_id_ok(digits):
            yield Match("sa_id", m.group(), m.start(), m.end(), digits)


def _vats(text: str, day_first: bool) -> Iterator[Match]:
    for m in _VAT.finditer(text):
        value = normalize.normalize_vat(m.group("number"))
        if value is not None:
            start, end = m.span("number")
            yield Match("vat", m.group("number"), start, end, value)


def _dates(text: str, day_first: bool) -> Iterator[Match]:
    for m in _DATE.finditer(text):
        value = normalize.normalize_date(m.group(), day_first)
        if value is not None:
            yield Match("date", m.group(), m.start(), m.end(), value)


def _amounts(text: str, day_first: bool) -> Iterator[Match]:
    for m in _AMOUNT.finditer(text):
        value = normalize.normalize_amount(m.group())
        if value is not None:
            yield Match("amount", m.group(), m.start(), m.end(), value)


def _invoice_numbers(text: str, day_first: bool) -> Iterator[Match]:
    for m in _INVOICE_NO.finditer(text):
        start, end = m.span("number")
        while end > start and text[end - 1] in "./_-":  # trailing punctuation
            end -= 1
        if end - start >= 2:
            yield Match("invoice_no", text[start:end], start, end, text[start:end])


_FINDERS: Dict[str, Callable[[str, bool], Iterator[Match]]] = {
    "date": _dates,
    "amount": _amounts,
    "email": _emails,
    "phone": _phones,
    "sa_id": _sa_ids,
    "vat": _vats,
    "invoice_no": _invoice_numbers,
}


def find(
    text: str, kinds: Optional[Iterable[str]] = None, day_first: bool = True
) -> List[Match]:
    """All candidates of the chosen kinds (default: all), in text order."""
    wanted = set(KINDS if kinds is None else kinds)
    unknown = wanted - set(KINDS)
    if unknown:
        raise ValueError(
            f"unknown kinds {sorted(unknown)}; choose from: {', '.join(KINDS)}"
        )
    found: List[Match] = []
    for kind in KINDS:
        if kind in wanted:
            found.extend(_FINDERS[kind](text, day_first))
    found.sort(key=lambda m: (m.start, m.end, m.kind))
    return found
