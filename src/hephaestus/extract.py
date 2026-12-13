"""Extract: pull named fields out of a document, and check every answer.

    result = extract(text, INVOICE)           # or your own list of FieldSpec

The model is asked to COPY each value exactly as written in the document (or
say null). Nothing it returns is trusted until two checks pass:

  1. Grounding: the copied text must really occur in the document. Its
     position (start, end) is recorded as evidence. If the model returned a
     normalized form instead (e.g. 4310.55 for "R4 310,55"), the finder is
     used to look for a matching value in the text; if none exists the field
     is rejected.
  2. Validation: a field with a kind (date, amount, vat, ...) must pass the
     normalizer of that kind (normalize.py / patterns.py). "13/13/2026" is
     rejected even if it is in the document.

A rejected or missing field is None with a reason, never a guess. Long
documents are cut into chunks (chunker.py); a field already found is not asked
for again. `complete` says whether every required field passed; later routing
(step 9) uses it to decide whether a bigger model should try again.

The model sees only the document text. It cannot add values the document does
not contain, because anything not found in the text is thrown away.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from hephaestus import chunker, engine, find, normalize, patterns

TEXT = "text"
KINDS = (TEXT, "date", "amount", "email", "phone", "sa_id", "vat", "invoice_no")
DEFAULT_CHUNK_CHARS = 3000
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")

SYSTEM = (
    "You extract data from a document. Copy each value exactly as it is "
    "written in the document, character for character. If a value is not in "
    "the document, answer null. Never guess and never invent values. "
    "Reply with JSON only."
)


@dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: str = TEXT
    description: str = ""
    required: bool = False


INVOICE = (
    FieldSpec("invoice_no", "invoice_no", "the invoice number", True),
    FieldSpec("invoice_date", "date", "the date the invoice was issued", True),
    FieldSpec("due_date", "date", "the date payment is due"),
    FieldSpec("supplier_name", TEXT, "the company that issued the invoice", True),
    FieldSpec("supplier_vat", "vat", "the VAT number of the supplier"),
    FieldSpec("customer_name", TEXT, "the company or person being billed"),
    FieldSpec("total", "amount", "the final total payable, including VAT", True),
    FieldSpec("vat_amount", "amount", "the VAT amount charged"),
)

QUOTE = (
    FieldSpec("quote_no", "invoice_no", "the quotation number", True),
    FieldSpec("quote_date", "date", "the date the quote was issued", True),
    FieldSpec("valid_until", "date", "the date the quote expires"),
    FieldSpec("supplier_name", TEXT, "the company that issued the quote", True),
    FieldSpec("customer_name", TEXT, "the company or person being quoted"),
    FieldSpec("total", "amount", "the final total, including VAT", True),
)

SCHEMAS: Dict[str, Tuple[FieldSpec, ...]] = {"invoice": INVOICE, "quote": QUOTE}


def parse_fields(params: Dict[str, Any]) -> List[FieldSpec]:
    """Field list from job params: {"schema": "invoice"} or {"fields": [...]}.

    A field is a name (text) or {"name", "kind", "description", "required"}.
    """
    if "schema" in params:
        name = params["schema"]
        if name not in SCHEMAS:
            raise ValueError(
                f"unknown schema {name!r}; choose from: {', '.join(SCHEMAS)}"
            )
        return list(SCHEMAS[name])
    raw = params.get("fields")
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            "params needs 'schema' (one of: %s) or a non-empty 'fields' list"
            % ", ".join(SCHEMAS)
        )
    fields: List[FieldSpec] = []
    for item in raw:
        spec = item if isinstance(item, dict) else {"name": item}
        name = spec.get("name")
        kind = spec.get("kind", TEXT)
        if not isinstance(name, str) or not _NAME.match(name):
            raise ValueError(f"bad field name {name!r}: use a-z, 0-9, _ (max 40)")
        if kind not in KINDS:
            choices = ", ".join(KINDS)
            raise ValueError(f"bad kind {kind!r} for {name}; choose: {choices}")
        if any(f.name == name for f in fields):
            raise ValueError(f"field {name!r} is listed twice")
        fields.append(
            FieldSpec(name, kind, str(spec.get("description", "")),
                      bool(spec.get("required", False)))
        )
    return fields


def _validate(kind: str, raw: str, day_first: bool) -> Optional[str]:
    """The cleaned value if `raw` is a valid `kind`, else None."""
    raw = raw.strip()
    if kind == TEXT:
        return raw or None
    if kind == "date":
        return normalize.normalize_date(raw, day_first)
    if kind == "amount":
        return normalize.normalize_amount(raw)
    if kind == "phone":
        return normalize.normalize_phone(raw)
    if kind == "vat":
        return normalize.normalize_vat(raw)
    if kind == "sa_id":
        digits = raw.replace(" ", "")
        return digits if patterns.SA_ID.fullmatch(raw) and patterns.sa_id_ok(
            digits) else None
    if kind == "email":
        return raw.lower() if patterns.EMAIL.fullmatch(raw) else None
    if kind == "invoice_no":
        ok = 2 <= len(raw) <= 25 and any(c.isdigit() for c in raw)
        return raw if ok and " " not in raw else None
    raise ValueError(f"unknown kind {kind!r}")


def literal_span(text: str, raw: str) -> Optional[Tuple[int, int]]:
    """Where `raw` occurs in text (whitespace and case may differ)."""
    words = raw.split()
    if not words:
        return None
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(w) for w in words) + r"(?!\w)"
    m = re.search(pattern, text, re.IGNORECASE)
    return (m.start(), m.end()) if m else None


def _ground(
    text: str, raw: str, kind: str, day_first: bool
) -> Optional[Tuple[int, int]]:
    """Position of the value in the text, or None if it is not there."""
    span = literal_span(text, raw)
    if span:
        return span
    if kind in find.KINDS:  # model gave a cleaned form; look for the original
        wanted = _validate(kind, raw, day_first)
        if wanted is not None:
            for m in find.find(text, [kind], day_first=day_first):
                if m.value == wanted:
                    return (m.start, m.end)
    return None


def _schema(fields: Sequence[FieldSpec]) -> Dict[str, Any]:
    value = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    return {
        "type": "object",
        "properties": {f.name: value for f in fields},
        "required": [f.name for f in fields],
        "additionalProperties": False,
    }


def _prompt(fields: Sequence[FieldSpec], chunk: str) -> str:
    lines = []
    for f in fields:
        what = f.description or f.name.replace("_", " ")
        lines.append(f'- "{f.name}": {what}')
    return (
        "Fields to extract (use exactly these names as JSON keys):\n"
        + "\n".join(lines)
        + "\n\nDocument:\n<<<\n" + chunk + "\n>>>\n\n"
        "Reply with one JSON object. Each value is the text copied from the "
        "document, or null if it is not there."
    )


def ask_json(
    prompt: str, system: str, schema: Dict[str, Any], max_tokens: int
) -> Optional[Dict[str, Any]]:
    """Ask the model for one JSON object shaped by `schema`.

    Returns the object, or None if the reply was cut off or is not a JSON
    object. Shared by every model task, so the failure case is handled once.
    """
    done = engine.get_engine().complete(
        prompt,
        system=system,
        max_tokens=max_tokens,
        temperature=0.0,
        json_schema=schema,
    )
    if not done.finished:
        return None
    try:
        data = json.loads(done.text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _ask(
    fields: Sequence[FieldSpec], chunk: str, max_tokens: int
) -> Optional[Dict[str, Any]]:
    return ask_json(_prompt(fields, chunk), SYSTEM, _schema(fields), max_tokens)


def extract(
    text: str,
    fields: Sequence[FieldSpec],
    day_first: bool = True,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
) -> Dict[str, Any]:
    """Extract and verify `fields` from `text`. See the module docstring."""
    results: Dict[str, Dict[str, Any]] = {
        f.name: {"value": None, "text": None, "start": None, "end": None,
                 "ok": False, "reason": "not found"}
        for f in fields
    }
    chunks = chunker.chunk_text(text, max_chars=chunk_chars)
    calls = 0
    for chunk in chunks:
        todo = [f for f in fields if not results[f.name]["ok"]]
        if not todo:
            break
        calls += 1
        answer = _ask(todo, chunk.text, max_tokens=40 * len(todo) + 40)
        if answer is None:
            for f in todo:
                if results[f.name]["reason"] == "not found":
                    results[f.name]["reason"] = "model reply was not valid JSON"
            continue
        for f in todo:
            raw = answer.get(f.name)
            if not isinstance(raw, str) or not raw.strip() or raw.strip() == "null":
                continue
            span = _ground(chunk.text, raw, f.kind, day_first)
            if span is None:
                results[f.name]["reason"] = "value is not in the document"
                continue
            value = _validate(f.kind, chunk.text[span[0]:span[1]], day_first)
            if value is None:
                results[f.name]["reason"] = f"not a valid {f.kind}"
                continue
            results[f.name] = {
                "value": value,
                "text": chunk.text[span[0]:span[1]],
                "start": chunk.start + span[0],
                "end": chunk.start + span[1],
                "ok": True,
                "reason": None,
            }
    missing = [f.name for f in fields if f.required and not results[f.name]["ok"]]
    return {
        "fields": results,
        "missing": missing,
        "complete": not missing,
        "chunks": len(chunks),
        "model_calls": calls,
    }


def result_ok(result: Dict[str, Any]) -> bool:
    """Is this extract result good enough to keep without a second opinion?

    Not if a required field is missing, or if the model gave a value that the
    checks threw out (not in the document, not a valid date, bad JSON). A
    plain "not found" for an optional field is fine: the document may simply
    not contain it.
    """
    if not result["complete"]:
        return False
    return all(e["reason"] in (None, "not found") for e in result["fields"].values())


def reuse_result(cached: Dict[str, Any], text: str) -> Optional[Dict[str, Any]]:
    """Adapt a stored result to a near-copy of its document, or None.

    Every accepted value must be found in the new text; positions are updated.
    If any is missing the result is not reused and the model runs again.
    """
    out = copy.deepcopy(cached)
    for entry in out["fields"].values():
        if not entry["ok"]:
            continue
        span = literal_span(text, entry["text"])
        if span is None:
            return None
        entry["text"] = text[span[0]:span[1]]
        entry["start"], entry["end"] = span
    return out
