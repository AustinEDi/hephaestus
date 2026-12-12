"""Shared patterns and checksum helpers.

The redactor and the normalizer both read from here, so there is exactly one
definition of what a phone number, an ID number or an email address looks
like. A pattern only says "this might be one"; the checksum helpers decide.
"""

from __future__ import annotations

import re
from datetime import date

EMAIL = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
)

# South African ID number: 13 digits, optionally written as 6 + 4 + 3.
SA_ID = re.compile(r"(?<!\d)\d{6} ?\d{4} ?\d{3}(?!\d)")

# 13 to 19 digits, optionally grouped with spaces or dashes (checked with Luhn).
CARD = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")

# A bank account number is only recognised right after a label such as
# "Account no:", because a bare run of digits is far too ambiguous.
ACCOUNT = re.compile(
    r"(?i)\b(?:account|acc|acct)\b\.?\s*(?:no|nr|num|number|#)?\.?\s*[:#-]?\s*"
    r"(?P<number>\d(?: ?\d){6,17})(?!\d)"
)

# South African phone number: 0xx xxx xxxx, +27 xx xxx xxxx or 0027 ...
PHONE = re.compile(
    r"(?<![\w+])(?:\+27|0027|0)[ \-().]*[1-9](?:[ \-().]*\d){8}(?!\d)"
)


def luhn_ok(digits: str) -> bool:
    """The Luhn checksum used by card numbers and South African ID numbers."""
    if not digits.isdigit():
        return False
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _valid_birth_date(yy: int, mm: int, dd: int) -> bool:
    for century in (1900, 2000):
        try:
            date(century + yy, mm, dd)
            return True
        except ValueError:
            continue
    return False


def sa_id_ok(digits: str) -> bool:
    """True if `digits` is a well-formed South African ID number.

    13 digits, a real birth date (YYMMDD), a citizenship digit of 0 or 1, and a
    correct Luhn check digit.
    """
    if len(digits) != 13 or not digits.isdigit():
        return False
    if not _valid_birth_date(int(digits[0:2]), int(digits[2:4]), int(digits[4:6])):
        return False
    if digits[10] not in "01":
        return False
    return luhn_ok(digits)
