"""Reader: classify, summarize, ask a question of a document, compare two.

Same rule as extract.py: the model proposes, plain code checks.

  classify      the label must be one of yours; the model must also quote the
                words that justify it, and the quote must really be in the text.
  summarize     long text is summarized piece by piece, then combined
                (map-reduce). Every number in the summary is checked against
                the source; numbers that are not there are reported.
  ask_document  the best-matching passages are picked by plain keyword
                scoring (no model), the answer must come with a supporting
                quote that is really in the document. No quote, no "supported".
  compare       with fields: both documents go through extract and the values
                are compared by code. Without fields: a line diff by code.
                The model only writes an optional plain-language explanation.

Each function returns plain data (JSON-serialisable). A check that fails is
reported (`supported`, `confident`, `unsupported_numbers`, `reason`); nothing
is silently trusted or silently dropped.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from hephaestus import chunker, engine, extract

Labels = Union[Sequence[str], Dict[str, str]]

DEFAULT_CHUNK_CHARS = 3000
ASK_CHUNK_CHARS = 1500
COMPARE_SEPARATOR = "\n=== DOCUMENT B ===\n"
MAX_LINES = 3000
MAX_LISTED = 50
MAX_ROUNDS = 5

_NUM_PLAIN = re.compile(r"\d+(?:[.,]\d+)*")
_NUM_GROUPED = re.compile(r"\d{1,3}(?:[  ,.]\d{3})+(?:[.,]\d+)?")
_WORD = re.compile(r"[a-z0-9]{3,}")
_STOP = frozenset(
    "the and for are was were what which who whom when where how why does did "
    "this that these those with from into about have has had will would can "
    "could should not you your our their its than then them they any all".split()
)


# --- shared helpers ---------------------------------------------------------


def int_param(params: Dict[str, Any], key: str, default: int, low: int,
               high: int) -> int:
    value = params.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"params.{key} must be a whole number")
    if not low <= value <= high:
        raise ValueError(f"params.{key} must be between {low} and {high}")
    return value


def _digit_forms(text: str) -> Set[str]:
    forms = set()
    for pattern in (_NUM_PLAIN, _NUM_GROUPED):
        for m in pattern.finditer(text):
            forms.add(re.sub(r"\D", "", m.group()))
    return forms


def unsupported_numbers(answer: str, source: str) -> List[str]:
    """Numbers in `answer` that do not appear in `source` (single digits are
    ignored). "4 310,55" and "4,310.55" count as the same number."""
    known = _digit_forms(source)
    bad: List[Tuple[int, str]] = []

    def check(match: "re.Match[str]") -> str:
        digits = re.sub(r"\D", "", match.group())
        if len(digits) >= 2 and digits not in known:
            bad.append((match.start(), match.group()))
        return " " * len(match.group())  # blank it so its parts are not re-read

    rest = _NUM_GROUPED.sub(check, answer)  # "84 215.40" is one number
    _NUM_PLAIN.sub(check, rest)
    out: List[str] = []
    for _, number in sorted(bad):  # in the order they appear in the answer
        if number not in out:
            out.append(number)
    return out


def _ground(chunks: Sequence[chunker.Chunk], quote: Any) -> Optional[Dict[str, Any]]:
    """Where `quote` occurs in the document (searched chunk by chunk)."""
    if not isinstance(quote, str) or not quote.strip():
        return None
    for c in chunks:
        span = extract.literal_span(c.text, quote)
        if span:
            return {"text": c.text[span[0]:span[1]], "start": c.start + span[0],
                    "end": c.start + span[1]}
    return None


def _nullable_string() -> Dict[str, Any]:
    return {"anyOf": [{"type": "string"}, {"type": "null"}]}


# --- classify ---------------------------------------------------------------


def parse_labels(params: Dict[str, Any]) -> Dict[str, str]:
    raw = params.get("labels")
    if isinstance(raw, dict):
        labels = {str(k): str(v) for k, v in raw.items()}
    elif isinstance(raw, list):
        labels = {str(k): "" for k in raw}
    else:
        raise ValueError("params.labels is required: a list of names, or "
                         "{name: description}")
    if not 2 <= len(labels) <= 20:
        raise ValueError("params.labels needs between 2 and 20 labels")
    if len(labels) != len(raw):
        raise ValueError("params.labels has a repeated label")
    for name in labels:
        if not name.strip() or len(name) > 40 or name == "unknown":
            raise ValueError(f"bad label {name!r}: 1-40 characters, not 'unknown'")
    return labels


def classify(text: str, labels: Dict[str, str],
             chunk_chars: int = DEFAULT_CHUNK_CHARS) -> Dict[str, Any]:
    """Pick one label for the document (judged on its first chunk)."""
    chunks = chunker.chunk_text(text, max_chars=chunk_chars)
    if not chunks:
        raise ValueError("the document is empty")
    first = chunks[0]
    lines = [f'- "{n}"' + (f": {d}" if d else "") for n, d in labels.items()]
    prompt = (
        "Labels:\n" + "\n".join(lines) + '\n- "unknown": none of the above fits'
        "\n\nDocument:\n<<<\n" + first.text + "\n>>>\n\n"
        "Reply with JSON: \"label\" is exactly one of the labels, and \"quote\" "
        "is a short passage copied word for word from the document that shows "
        "why."
    )
    schema = {
        "type": "object",
        "properties": {
            "label": {"enum": list(labels) + ["unknown"]},
            "quote": _nullable_string(),
        },
        "required": ["label", "quote"],
        "additionalProperties": False,
    }
    system = ("You classify documents. Choose exactly one label. If no label "
              "clearly fits, choose unknown. Reply with JSON only.")
    answer = extract.ask_json(prompt, system, schema, max_tokens=120)
    truncated = len(chunks) > 1
    base = {"label": None, "confident": False, "evidence": None,
            "truncated": truncated, "reason": None}
    if answer is None:
        return {**base, "reason": "model reply was not valid JSON"}
    label = answer.get("label")
    if label not in labels:
        return {**base, "reason": "model chose unknown"
                if label == "unknown" else "model chose a label that is not allowed"}
    evidence = _ground([first], answer.get("quote"))
    if evidence is None:
        return {**base, "label": label,
                "reason": "supporting quote is not in the document"}
    return {**base, "label": label, "confident": True, "evidence": evidence}


def classify_reuse(cached: Dict[str, Any], text: str) -> Optional[Dict[str, Any]]:
    """Adapt a stored classification to a near-copy: the quote must be there."""
    evidence = cached.get("evidence")
    if not cached.get("confident") or not evidence:
        return None
    span = extract.literal_span(text, evidence["text"])
    if span is None:
        return None
    out = dict(cached)
    out["evidence"] = {"text": text[span[0]:span[1]], "start": span[0],
                       "end": span[1]}
    return out


def classify_ok(result: Dict[str, Any]) -> bool:
    return bool(result["confident"])


# --- summarize --------------------------------------------------------------


def _bullets(text: str) -> List[str]:
    out: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"^(?:[-*•]|\d+[.)])\s*(.+)$", line)
        if m:
            out.append(m.group(1).strip())
        elif line and out:
            out[-1] += " " + line
        elif line:
            out.append(line)
    return out


def _summary_call(piece: str, max_bullets: int, focus: Optional[str],
                  combine: bool) -> Tuple[str, bool]:
    what = ("the partial summaries below into one summary" if combine
            else "the text below")
    focus_line = f" Pay most attention to: {focus}." if focus else ""
    prompt = (
        f"Summarize {what} in at most {max_bullets} short bullet points. "
        "Use only facts stated in the text. Keep numbers and names exactly as "
        f"written. Start every bullet with '- '.{focus_line}\n\n"
        "Text:\n<<<\n" + piece + "\n>>>"
    )
    done = engine.get_engine().complete(
        prompt,
        system="You write accurate, brief summaries and never add facts.",
        max_tokens=60 * max_bullets + 40,
        temperature=0.0,
    )
    return done.text, not done.finished


def summarize(text: str, max_bullets: int = 5, focus: Optional[str] = None,
              chunk_chars: int = DEFAULT_CHUNK_CHARS) -> Dict[str, Any]:
    """Map-reduce summary with a check that its numbers come from the text."""
    chunks = chunker.chunk_text(text, max_chars=chunk_chars)
    if not chunks:
        raise ValueError("the document is empty")
    pieces = [c.text for c in chunks]
    calls, cut_off, combine = 0, False, False
    for _ in range(MAX_ROUNDS):
        outs = []
        for piece in pieces:
            out, cut = _summary_call(piece, max_bullets, focus, combine)
            outs.append(out)
            calls += 1
            cut_off = cut_off or cut
        if len(outs) == 1:
            break
        joined = "\n".join(outs)
        combine = True
        pieces = ([joined] if len(joined) <= chunk_chars else
                  [c.text for c in chunker.chunk_text(joined, chunk_chars)])
    else:
        outs = ["\n".join(outs)]
    bullets = _bullets(outs[0])[:max_bullets]
    summary = "\n".join("- " + b for b in bullets)
    return {
        "summary": summary,
        "bullets": bullets,
        "chunks": len(chunks),
        "model_calls": calls,
        "unsupported_numbers": unsupported_numbers(summary, text),
        "cut_off": cut_off,
    }


def summarize_ok(result: Dict[str, Any]) -> bool:
    return not result["unsupported_numbers"] and not result["cut_off"]


# --- ask_document -----------------------------------------------------------


def _pick_passages(chunks: Sequence[chunker.Chunk], question: str,
                   top_k: int) -> List[chunker.Chunk]:
    if len(chunks) <= top_k:
        return list(chunks)
    words = set(_WORD.findall(question.lower())) - _STOP
    scored = []
    for c in chunks:
        lower = c.text.lower()
        scored.append((sum(1 for w in words if w in lower), -c.index, c))
    best = sorted(scored, key=lambda t: (t[0], t[1]), reverse=True)[:top_k]
    return sorted((t[2] for t in best), key=lambda c: c.index)


def ask_document(text: str, question: str, chunk_chars: int = ASK_CHUNK_CHARS,
                 top_k: int = 2) -> Dict[str, Any]:
    """Answer a question from the document, with a quote as evidence."""
    chunks = chunker.chunk_text(text, max_chars=chunk_chars)
    if not chunks:
        raise ValueError("the document is empty")
    passages = _pick_passages(chunks, question, top_k)
    context = "\n---\n".join(c.text for c in passages)
    prompt = (
        "Passages:\n<<<\n" + context + "\n>>>\n\nQuestion: " + question + "\n\n"
        "Answer using only the passages. If the passages do not contain the "
        "answer, use null for both fields. \"answer\" is a short answer. "
        "\"quote\" is the sentence or phrase copied word for word from the "
        "passages that proves the answer."
    )
    schema = {
        "type": "object",
        "properties": {"answer": _nullable_string(), "quote": _nullable_string()},
        "required": ["answer", "quote"],
        "additionalProperties": False,
    }
    system = ("You answer questions about a document using only the passages "
              "given. Never use outside knowledge. Reply with JSON only.")
    answer = extract.ask_json(prompt, system, schema, max_tokens=200)
    out: Dict[str, Any] = {
        "answer": None, "supported": False, "evidence": None, "reason": None,
        "passages": [{"start": c.start, "end": c.end} for c in passages],
        "unsupported_numbers": [], "model_calls": 1,
    }
    if answer is None:
        out["reason"] = "model reply was not valid JSON"
        return out
    reply = answer.get("answer")
    if not isinstance(reply, str) or not reply.strip():
        out["reason"] = "not answered in the document"
        return out
    out["answer"] = reply.strip()
    out["unsupported_numbers"] = unsupported_numbers(out["answer"], text)
    out["evidence"] = _ground(passages, answer.get("quote"))
    out["supported"] = out["evidence"] is not None
    if not out["supported"]:
        out["reason"] = "supporting quote is not in the document"
    return out


def ask_ok(result: Dict[str, Any]) -> bool:
    return bool(result["supported"])


# --- compare ----------------------------------------------------------------


def join_for_compare(a: str, b: str) -> str:
    """Build the input of a compare job from two documents."""
    if COMPARE_SEPARATOR in a or COMPARE_SEPARATOR in b:
        raise ValueError("a document contains the compare separator line")
    return a + COMPARE_SEPARATOR + b


def split_for_compare(text: str) -> Tuple[str, str]:
    if COMPARE_SEPARATOR not in text:
        raise ValueError(
            "compare input must be two documents joined with "
            "reader.join_for_compare(a, b) (or Client.submit_compare)"
        )
    a, b = text.split(COMPARE_SEPARATOR, 1)
    return a, b


def _same_value(x: Any, y: Any) -> bool:
    if isinstance(x, str) and isinstance(y, str):
        return " ".join(x.lower().split()) == " ".join(y.lower().split())
    return bool(x == y)


def _compare_fields(a: str, b: str, fields: List[extract.FieldSpec],
                    day_first: bool) -> Dict[str, Any]:
    ra = extract.extract(a, fields, day_first=day_first)
    rb = extract.extract(b, fields, day_first=day_first)
    rows: Dict[str, Dict[str, Any]] = {}
    for f in fields:
        ea, eb = ra["fields"][f.name], rb["fields"][f.name]
        va, vb = ea["value"], eb["value"]
        if ea["ok"] and eb["ok"]:
            status = "same" if _same_value(va, vb) else "different"
        elif ea["ok"]:
            status = "only_a"
        elif eb["ok"]:
            status = "only_b"
        else:
            status = "missing_both"
        rows[f.name] = {"a": va, "b": vb, "status": status}
    differing = [n for n, r in rows.items()
                 if r["status"] in ("different", "only_a", "only_b")]
    return {
        "mode": "fields", "fields": rows, "different": differing,
        "same": not differing,
        "model_calls": ra["model_calls"] + rb["model_calls"],
    }


def _lines(text: str) -> List[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _numbers(text: str) -> Dict[str, str]:
    found: Dict[str, str] = {}
    for m in _NUM_GROUPED.finditer(text):
        found.setdefault(re.sub(r"\D", "", m.group()), m.group())
    for m in _NUM_PLAIN.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if len(digits) >= 2:
            found.setdefault(digits, m.group())
    return found


def _compare_text(a: str, b: str, explain: bool) -> Dict[str, Any]:
    la, lb = _lines(a), _lines(b)
    if len(la) > MAX_LINES or len(lb) > MAX_LINES:
        raise ValueError(f"documents have more than {MAX_LINES} lines; "
                         "compare them with fields instead")
    matcher = difflib.SequenceMatcher(None, la, lb, autojunk=False)
    removed: List[str] = []
    added: List[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("delete", "replace"):
            removed.extend(la[i1:i2])
        if tag in ("insert", "replace"):
            added.extend(lb[j1:j2])
    na, nb = _numbers(a), _numbers(b)
    out: Dict[str, Any] = {
        "mode": "text",
        "same": not removed and not added,
        "similarity": round(matcher.ratio(), 3),
        "removed": [x[:300] for x in removed[:MAX_LISTED]],
        "added": [x[:300] for x in added[:MAX_LISTED]],
        "removed_count": len(removed), "added_count": len(added),
        "numbers_only_in_a": [na[k] for k in na if k not in nb][:MAX_LISTED],
        "numbers_only_in_b": [nb[k] for k in nb if k not in na][:MAX_LISTED],
        "model_calls": 0,
    }
    if explain and not out["same"]:
        diff_text = ("Removed:\n" + "\n".join(out["removed"]) +
                     "\n\nAdded:\n" + "\n".join(out["added"]))[:2500]
        prompt = (
            "Two versions of a document differ as listed below. Describe the "
            "main differences in at most 4 short bullet points. Use only what "
            "is listed. Start every bullet with '- '.\n\n" + diff_text
        )
        done = engine.get_engine().complete(
            prompt, system="You describe differences accurately and add no "
            "facts.", max_tokens=240, temperature=0.0)
        out["explanation"] = done.text
        out["unsupported_numbers"] = unsupported_numbers(done.text, a + "\n" + b)
        out["model_calls"] = 1
    return out


def compare(text: str, fields: Optional[List[extract.FieldSpec]] = None,
            explain: bool = False, day_first: bool = True) -> Dict[str, Any]:
    """Compare the two documents inside `text` (see join_for_compare)."""
    a, b = split_for_compare(text)
    if not a.strip() or not b.strip():
        raise ValueError("both documents must have text")
    if fields:
        return _compare_fields(a, b, fields, day_first)
    return _compare_text(a, b, explain)
