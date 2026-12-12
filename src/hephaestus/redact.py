"""Redactor: mask personal identifiers before text goes anywhere else.

    result = redact("Call 060 849 2258 or mail a@b.co")
    result.text      -> "Call [PHONE_1] or mail [EMAIL_1]"
    result.counts    -> {"phone": 1, "email": 1}
    result.mapping   -> {"[PHONE_1]": "060 849 2258", "[EMAIL_1]": "a@b.co"}

The mapping holds the originals. Keep it in memory only: never write it to the
database, the cache or a log. `restore` puts the originals back into any text
(for example a model's answer) that still contains the placeholders.

What is masked (priority order when two matches overlap):
    id       South African ID numbers (real birth date and valid checksum)
    card     card numbers (13-19 digits with a valid Luhn checksum)
    email    email addresses
    account  bank account numbers, only right after a label like "Account no"
    phone    South African phone numbers

The same original value always gets the same placeholder, so a model can still
see that two mentions are the same person or number. Plain text that already
contains something like "[ID_1]" would be mixed up by `restore`; real
documents do not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

from hephaestus import patterns

KINDS = ("id", "card", "email", "account", "phone")

_LABELS = {
    "id": "ID",
    "card": "CARD",
    "email": "EMAIL",
    "account": "ACCOUNT",
    "phone": "PHONE",
}

Span = Tuple[int, int]


@dataclass
class Redaction:
    text: str
    mapping: Dict[str, str]  # placeholder -> original text
    counts: Dict[str, int]  # kind -> how many places were masked


def _spans(kind: str, text: str) -> Iterator[Span]:
    if kind == "id":
        for m in patterns.SA_ID.finditer(text):
            if patterns.sa_id_ok(m.group().replace(" ", "")):
                yield m.span()
    elif kind == "card":
        for m in patterns.CARD.finditer(text):
            digits = m.group().replace(" ", "").replace("-", "")
            if 13 <= len(digits) <= 19 and patterns.luhn_ok(digits):
                yield m.span()
    elif kind == "email":
        for m in patterns.EMAIL.finditer(text):
            yield m.span()
    elif kind == "account":
        for m in patterns.ACCOUNT.finditer(text):
            yield m.span("number")  # keep the label, mask only the digits
    elif kind == "phone":
        for m in patterns.PHONE.finditer(text):
            yield m.span()


def redact(text: str, kinds: Optional[Iterable[str]] = None) -> Redaction:
    """Mask the chosen kinds of identifier (default: all of KINDS)."""
    wanted = set(KINDS if kinds is None else kinds)
    unknown = wanted - set(KINDS)
    if unknown:
        raise ValueError(
            f"unknown kinds {sorted(unknown)}; choose from: {', '.join(KINDS)}"
        )

    taken: List[Tuple[int, int, str]] = []
    for kind in KINDS:  # fixed priority order, whatever order the caller used
        if kind not in wanted:
            continue
        for start, end in _spans(kind, text):
            if not any(start < e and s < end for s, e, _ in taken):
                taken.append((start, end, kind))
    taken.sort()

    mapping: Dict[str, str] = {}
    placeholder_of: Dict[Tuple[str, str], str] = {}
    counters: Dict[str, int] = {}
    counts: Dict[str, int] = {}
    parts: List[str] = []
    position = 0
    for start, end, kind in taken:
        original = text[start:end]
        placeholder = placeholder_of.get((kind, original))
        if placeholder is None:
            counters[kind] = counters.get(kind, 0) + 1
            placeholder = f"[{_LABELS[kind]}_{counters[kind]}]"
            placeholder_of[(kind, original)] = placeholder
            mapping[placeholder] = original
        counts[kind] = counts.get(kind, 0) + 1
        parts.append(text[position:start])
        parts.append(placeholder)
        position = end
    parts.append(text[position:])
    return Redaction("".join(parts), mapping, counts)


def restore(text: str, mapping: Dict[str, str]) -> str:
    """Put the original values back wherever a placeholder appears."""
    for placeholder, original in mapping.items():
        text = text.replace(placeholder, original)
    return text
