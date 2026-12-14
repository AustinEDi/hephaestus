"""Task registry: a task is a function (text, params) -> JSON-serialisable result.

Each task has a version and a cache lifetime:
  - bump `version` whenever the task's prompt or logic changes, so results
    cached by the old version are never reused;
  - `ttl_days` is how long a result may be reused; 0 means never cache.

Tasks so far: two dummy tasks (echo, count_words) and four real ones that need
no model (normalize, redact, chunk, find), the diagnostic `prompt`, and the model
tasks extract, classify, summarize, ask_document and compare.

normalize, redact, chunk and find are registered with ttl_days=0: they are instant, so
caching saves nothing, and their results contain client text that should not
be kept in the cache.
"""

from __future__ import annotations

import contextvars
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from hephaestus import (
    chunker,
    embed,
    engine,
    entities,
    extract,
    find,
    normalize,
    reader,
    redact,
    tables,
)

TaskFunc = Callable[[str, Dict[str, Any]], Any]

DEFAULT_TTL_DAYS = 30


@dataclass(frozen=True)
class Task:
    name: str
    func: TaskFunc
    version: int
    ttl_seconds: float  # 0 means results of this task are never cached
    model: bool = False  # True: the result depends on which model answers
    # result -> good enough? A failed check sends the job to the bigger model.
    check: Optional[Callable[[Any], bool]] = None
    # (stored result, new text) -> result adapted to it, or None. Having one
    # makes the task eligible for the semantic cache (see semcache.py).
    reuse: Optional[Callable[[Any, str], Optional[Any]]] = None


# The worker's database connection while a task runs (for tasks that need it).
current_conn: "contextvars.ContextVar[Optional[sqlite3.Connection]]" = (
    contextvars.ContextVar("hephaestus_conn", default=None)
)


_REGISTRY: Dict[str, Task] = {}


def register(
    name: str,
    version: int = 1,
    ttl_days: float = DEFAULT_TTL_DAYS,
    model: bool = False,
    check: Optional[Callable[[Any], bool]] = None,
    reuse: Optional[Callable[[Any, str], Optional[Any]]] = None,
) -> Callable[[TaskFunc], TaskFunc]:
    """Decorator: make a function available as the task `name`."""
    if version < 1:
        raise ValueError("version must be 1 or higher")
    if ttl_days < 0:
        raise ValueError("ttl_days must not be negative")

    def decorate(func: TaskFunc) -> TaskFunc:
        if name in _REGISTRY:
            raise ValueError(f"task already registered: {name}")
        _REGISTRY[name] = Task(
            name, func, version, ttl_days * 86400, model, check, reuse
        )
        return func

    return decorate


def get(name: str) -> Optional[Task]:
    return _REGISTRY.get(name)


def names() -> List[str]:
    return sorted(_REGISTRY)


@register("echo")
def echo(text: str, params: Dict[str, Any]) -> Any:
    """Return the input unchanged."""
    return text


@register("count_words")
def count_words(text: str, params: Dict[str, Any]) -> Any:
    """Return the word and character counts of the input."""
    return {"words": len(text.split()), "chars": len(text)}


@register("normalize", ttl_days=0)
def normalize_task(text: str, params: Dict[str, Any]) -> Any:
    """Normalize one value. params: kind (required), day_first (dates only).

    Returns {"kind", "value", "ok"}; value is None (ok False) if the input
    cannot be read with confidence.
    """
    kind = params.get("kind")
    if kind not in normalize.KINDS:
        choices = ", ".join(normalize.KINDS)
        raise ValueError(f"params.kind is required; one of: {choices}")
    value = normalize.normalize(kind, text, day_first=params.get("day_first", True))
    return {"kind": kind, "value": value, "ok": value is not None}


@register("redact", ttl_days=0)
def redact_task(text: str, params: Dict[str, Any]) -> Any:
    """Mask personal identifiers. params: kinds (optional list).

    Returns {"text": masked text, "counts": {kind: number masked}}. The original
    values are deliberately not returned: a job result is stored in the
    database, and the point of redacting is to keep the originals out of it.
    """
    result = redact.redact(text, params.get("kinds"))
    return {"text": result.text, "counts": result.counts}


@register("chunk", ttl_days=0)
def chunk_task(text: str, params: Dict[str, Any]) -> Any:
    """Split text into chunks. params: max_chars (4000), overlap_chars (0).

    Returns {"chunks": [{"index", "start", "end", "text", "approx_tokens"}],
    "count"}.
    """
    chunks = chunker.chunk_text(
        text,
        max_chars=params.get("max_chars", 4000),
        overlap_chars=params.get("overlap_chars", 0),
    )
    return {
        "chunks": [
            {
                "index": c.index,
                "start": c.start,
                "end": c.end,
                "text": c.text,
                "approx_tokens": chunker.approx_tokens(c.text),
            }
            for c in chunks
        ],
        "count": len(chunks),
    }


@register("find", ttl_days=0)
def find_task(text: str, params: Dict[str, Any]) -> Any:
    """Locate dates, amounts, emails, phones, IDs, VAT and invoice numbers.

    params: kinds (optional list), day_first (dates, default True).
    Returns {"matches": [{"kind", "text", "start", "end", "value"}],
    "counts": {kind: number found}}.
    """
    matches = find.find(
        text, kinds=params.get("kinds"), day_first=params.get("day_first", True)
    )
    counts: Dict[str, int] = {}
    for m in matches:
        counts[m.kind] = counts.get(m.kind, 0) + 1
    return {
        "matches": [
            {"kind": m.kind, "text": m.text, "start": m.start, "end": m.end,
             "value": m.value}
            for m in matches
        ],
        "counts": counts,
    }


@register("table", ttl_days=0)
def table_task(text: str, params: Dict[str, Any]) -> Any:
    """Find tables and check their arithmetic (no model). params: min_rows (2).

    Returns {"tables": [{"start", "end", "header", "columns", "rows",
    "summary", "totals", "problems", "ok"}], "count", "problems"}. Rows and
    tables carry character offsets into the input.
    """
    min_rows = reader.int_param(params, "min_rows", 2, 1, 50)
    return tables.table_result(text, min_rows)


@register("prompt", ttl_days=0)
def prompt_task(text: str, params: Dict[str, Any]) -> Any:
    """Send the text to the model as it is. A test and diagnostic task.

    params: system, max_tokens (256), temperature (0.0).
    Returns {"text", "tokens_in", "tokens_out", "seconds", "finished"}.
    Real model tasks (extract, summarize, ...) come in later steps and add
    their own prompts, checks and caching.
    """
    done = engine.get_engine().complete(
        text,
        system=params.get("system"),
        max_tokens=params.get("max_tokens", 256),
        temperature=params.get("temperature", 0.0),
    )
    return {
        "text": done.text,
        "tokens_in": done.tokens_in,
        "tokens_out": done.tokens_out,
        "seconds": round(done.seconds, 2),
        "finished": done.finished,
    }


@register("extract", version=1, model=True, check=extract.result_ok,
          reuse=extract.reuse_result)
def extract_task(text: str, params: Dict[str, Any]) -> Any:
    """Pull named fields out of a document and verify each one.

    params: schema ("invoice" or "quote") or fields (list of names or
    {name, kind, description, required}); day_first (True); chunk_chars (3000).
    Returns {"fields": {name: {value, text, start, end, ok, reason}},
    "missing", "complete", "chunks", "model_calls"}. See extract.py.

    Results are cached like other model tasks (30 days); submit with
    no_cache=True for sensitive documents.
    """
    return extract.extract(
        text,
        extract.parse_fields(params),
        day_first=params.get("day_first", True),
        chunk_chars=params.get("chunk_chars", extract.DEFAULT_CHUNK_CHARS),
    )


@register("classify", version=1, model=True, check=reader.classify_ok,
          reuse=reader.classify_reuse)
def classify_task(text: str, params: Dict[str, Any]) -> Any:
    """Choose one label for a document. params: labels (list or {name: help}).

    Returns {"label", "confident", "evidence", "truncated", "reason"}; label is
    None if the model said unknown. See reader.py.
    """
    return reader.classify(
        text,
        reader.parse_labels(params),
        chunk_chars=params.get("chunk_chars", reader.DEFAULT_CHUNK_CHARS),
    )


@register("summarize", version=1, model=True, check=reader.summarize_ok)
def summarize_task(text: str, params: Dict[str, Any]) -> Any:
    """Summarize a document. params: max_bullets (5), focus, chunk_chars.

    Returns {"summary", "bullets", "chunks", "model_calls",
    "unsupported_numbers", "cut_off"}. See reader.py.
    """
    focus = params.get("focus")
    if focus is not None and (not isinstance(focus, str) or len(focus) > 100):
        raise ValueError("params.focus must be text of at most 100 characters")
    return reader.summarize(
        text,
        max_bullets=reader.int_param(params, "max_bullets", 5, 1, 10),
        focus=focus,
        chunk_chars=reader.int_param(
            params, "chunk_chars", reader.DEFAULT_CHUNK_CHARS, 500, 6000),
    )


@register("ask_document", version=1, model=True, check=reader.ask_ok)
def ask_document_task(text: str, params: Dict[str, Any]) -> Any:
    """Answer a question about a document. params: question (required),
    top_k (2), chunk_chars (1500).

    Returns {"answer", "supported", "evidence", "reason", "passages",
    "unsupported_numbers", "model_calls"}. See reader.py.
    """
    question = params.get("question")
    if not isinstance(question, str) or not question.strip() or len(question) > 500:
        raise ValueError("params.question is required (text, at most 500 characters)")
    return reader.ask_document(
        text,
        question.strip(),
        chunk_chars=reader.int_param(
            params, "chunk_chars", reader.ASK_CHUNK_CHARS, 300, 3000),
        top_k=reader.int_param(params, "top_k", 2, 1, 4),
    )


@register("compare", version=1, model=True)
def compare_task(text: str, params: Dict[str, Any]) -> Any:
    """Compare two documents. The input is reader.join_for_compare(a, b).

    params: schema or fields (compare those fields), or nothing (line diff);
    explain (False; adds a model-written summary of a line diff); day_first.
    See reader.py.
    """
    fields = (extract.parse_fields(params)
              if "schema" in params or "fields" in params else None)
    return reader.compare(
        text,
        fields,
        explain=bool(params.get("explain", False)),
        day_first=params.get("day_first", True),
    )


@register("entity_match", ttl_days=0)
def entity_match_task(text: str, params: Dict[str, Any]) -> Any:
    """Is this name one we already know? The input is the name.

    params: kind ("company"), top (5), register (False). With register=True the
    name is added to the registry when nothing matches ("new"). Returns
    {"kind", "key", "decision": match|possible|new, "candidates",
    "registered_id"}. Never merges anything. See entities.py.
    """
    conn = current_conn.get()
    if conn is None:
        raise RuntimeError("entity_match must run inside the worker")
    kind = entities.check_kind(params.get("kind", "company"))
    top = reader.int_param(params, "top", 5, 1, 20)
    embedder = embed.get_embedder()
    result = entities.match(conn, kind, text, embedder, top)
    result["registered_id"] = None
    if params.get("register") and result["decision"] == "new":
        result["registered_id"] = entities.register(conn, kind, text, embedder)
    return result
