"""Normalizer: turn messy values into one standard form. Plain code, no model.

Every function takes the raw text of one value and returns the standard form,
or None if the value cannot be read with confidence. Nothing here guesses
silently: when a value is unclear the answer is None, not a best guess.

    amount   "R4 310,55"      -> "4310.55"
    date     "3 Nov 2026"     -> "2026-11-03"
    phone    "060 849 2258"   -> "+27608492258"
    sa_id    "800101 5009 087" -> "8001015009087" (only if the checksum holds)
    vat      "VAT 4123456789" -> "4123456789"
    company  "ACME (Pty) Ltd" -> "acme"   (a comparison key, not a display name)

Known limits, kept on purpose:
  - A single separator followed by exactly three digits ("1,234" or "4.310")
    is read as a thousands separator, unless the number starts with 0.
  - Dates written as numbers are read day-first (South African style) unless
    day_first is False. A part larger than 12 settles the order by itself.
  - Month names are English only.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Callable, Dict, Optional

from hephaestus.patterns import sa_id_ok

KINDS = ("amount", "date", "phone", "sa_id", "vat", "company")

# ---------------------------------------------------------------- amounts

_CURRENCY = re.compile(r"(?i)\b(?:zar|rands?|usd|eur|gbp)\b|[R$€£]")
_SPACES = re.compile(r"[\s  ']")


def _parse_number(s: str) -> Optional[str]:
    """Return a plain '1234.56'-style string from digits, dots and commas."""
    dots, commas = s.count("."), s.count(",")
    if dots and commas:
        decimal = "." if s.rfind(".") > s.rfind(",") else ","
        thousands = "," if decimal == "." else "."
        if s.count(decimal) != 1:
            return None
        return s.replace(thousands, "").replace(decimal, ".")
    if not dots and not commas:
        return s
    sep = "." if dots else ","
    parts = s.split(sep)
    if len(parts) > 2:  # several separators: they can only be thousands marks
        if 1 <= len(parts[0]) <= 3 and all(len(p) == 3 for p in parts[1:]):
            return "".join(parts)
        return None
    head, tail = parts
    if len(tail) == 3 and 1 <= len(head) <= 3 and not head.startswith("0"):
        return head + tail  # "1,234" is one thousand two hundred thirty-four
    return head + "." + tail


def normalize_amount(raw: str) -> Optional[str]:
    s = raw.strip()
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1]
    s = _SPACES.sub("", _CURRENCY.sub("", s))
    if s.startswith("-"):
        negative = True
        s = s[1:]
    s = s.lstrip("+")
    if not s or not re.fullmatch(r"[\d.,]+", s) or not any(c.isdigit() for c in s):
        return None
    number = _parse_number(s)
    if number is None:
        return None
    try:
        value = Decimal(number).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except InvalidOperation:
        return None
    if negative and value != 0:
        value = -value
    return format(value, "f")


# ------------------------------------------------------------------ dates

_MONTH_NAMES = (
    "january february march april may june july august "
    "september october november december"
).split()
_MONTHS: Dict[str, int] = {name: i for i, name in enumerate(_MONTH_NAMES, 1)}
_MONTHS.update({name[:3]: i for i, name in enumerate(_MONTH_NAMES, 1)})
_MONTHS["sept"] = 9

_ISO = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$")
_NUMERIC = re.compile(r"^(\d{1,2})[-/. ](\d{1,2})[-/. ](\d{2}|\d{4})$")
_DAY_MONTH_WORD = re.compile(
    r"^(\d{1,2})(?:st|nd|rd|th)?[ \-/.]*([A-Za-z]+)\.?,?[ \-/.]*(\d{2}|\d{4})$"
)
_MONTH_WORD_DAY = re.compile(
    r"^([A-Za-z]+)\.? +(\d{1,2})(?:st|nd|rd|th)?,? +(\d{2}|\d{4})$"
)
_COMPACT = re.compile(r"^(\d{4})(\d{2})(\d{2})$")


def _year(text: str) -> int:
    value = int(text)
    if len(text) == 4:
        return value
    return 2000 + value if value < 70 else 1900 + value


def _make_date(year: int, month: int, day: int) -> Optional[str]:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def normalize_date(raw: str, day_first: bool = True) -> Optional[str]:
    s = raw.strip()
    m = _ISO.match(s) or _COMPACT.match(s)
    if m:
        return _make_date(int(m[1]), int(m[2]), int(m[3]))
    m = _NUMERIC.match(s)
    if m:
        a, b = int(m[1]), int(m[2])
        day, month = (a, b) if day_first else (b, a)
        if month > 12 and day <= 12:
            day, month = month, day
        return _make_date(_year(m[3]), month, day)
    m = _DAY_MONTH_WORD.match(s)
    if m and m[2].lower() in _MONTHS:
        return _make_date(_year(m[3]), _MONTHS[m[2].lower()], int(m[1]))
    m = _MONTH_WORD_DAY.match(s)
    if m and m[1].lower() in _MONTHS:
        return _make_date(_year(m[3]), _MONTHS[m[1].lower()], int(m[2]))
    return None


# ----------------------------------------------------- phone, ID, VAT, name


def normalize_phone(raw: str) -> Optional[str]:
    s = raw.strip()
    digits = re.sub(r"\D", "", s)
    if s.startswith("+"):
        if digits.startswith("27"):
            return "+" + digits if len(digits) == 11 else None
        return "+" + digits if 8 <= len(digits) <= 15 else None
    if digits.startswith("0027"):
        digits = digits[2:]
    if digits.startswith("27") and len(digits) == 11:
        return "+" + digits
    if digits.startswith("0") and len(digits) == 10:
        return "+27" + digits[1:]
    return None


def normalize_sa_id(raw: str) -> Optional[str]:
    digits = re.sub(r"\D", "", raw)
    return digits if sa_id_ok(digits) else None


def normalize_vat(raw: str) -> Optional[str]:
    """South African VAT numbers are 10 digits and start with 4."""
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 10 and digits.startswith("4"):
        return digits
    return None


_LEGAL_FORMS = {
    "pty", "ltd", "limited", "cc", "inc", "incorporated",
    "llc", "proprietary", "pvt", "npc",
}


def normalize_company(raw: str) -> Optional[str]:
    """A comparison key: lower case, no punctuation, no legal-form words."""
    s = re.sub(r"[^\w\s]", " ", raw.lower().replace("&", " and "))
    words = s.split()
    kept = [w for w in words if w not in _LEGAL_FORMS] or words
    return " ".join(kept) or None


# --------------------------------------------------------------- dispatcher

_SIMPLE: Dict[str, Callable[[str], Optional[str]]] = {
    "amount": normalize_amount,
    "phone": normalize_phone,
    "sa_id": normalize_sa_id,
    "vat": normalize_vat,
    "company": normalize_company,
}


def normalize(kind: str, raw: str, day_first: bool = True) -> Optional[str]:
    """Normalize `raw` as the given kind. Raises ValueError for an unknown kind."""
    if kind == "date":
        return normalize_date(raw, day_first)
    func = _SIMPLE.get(kind)
    if func is None:
        raise ValueError(f"unknown kind {kind!r}; choose one of: {', '.join(KINDS)}")
    return func(raw)
