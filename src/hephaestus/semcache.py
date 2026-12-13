"""Semantic cache: reuse the result for a near-copy of a document already done.

The exact cache (cache.py) only helps when the text is identical. The same
invoice scanned twice is never identical, so the second one would cost another
minute of model time. This cache finds it by meaning, but it is built to be
safe, not clever. A stored result is reused only if ALL of these hold:

  1. same task, version, parameters and models (the "scope");
  2. the document has exactly the same numbers in it (every digit sequence), so
     two invoices that differ only in an amount can never be mixed up;
  3. the embedding similarity is at least the threshold (default 0.97);
  4. the document length is within 25%;
  5. the task's own `reuse` check passes against the NEW text: for extract, every
     accepted value must be found in the new document (positions are updated);
     for classify, the evidence quote must be found.

Only results that passed their checks are stored, and only for tasks that have a
reuse check (extract, classify). A reused result carries
`"reused": {"similarity": 0.99, "entry": 7}` so it can always be told apart.
Needs the embedder (embed.py); with none configured this module does nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from hephaestus import embed

DEFAULT_THRESHOLD = 0.97
LENGTH_RATIO = 1.25
MAX_ENTRIES = 5000
_DIGITS = re.compile(r"\d+")


def threshold() -> float:
    return float(os.environ.get("HEPHAESTUS_SEMANTIC_THRESHOLD", DEFAULT_THRESHOLD))


@dataclass
class Probe:
    """Everything needed to look up and later store one document."""

    scope: str
    numsig: str
    chars: int
    vec: List[float]


def numbers_signature(text: str) -> str:
    return hashlib.sha1(
        " ".join(sorted(_DIGITS.findall(text))).encode()
    ).hexdigest()


def probe(
    embedder: embed.Embedder, task: str, version: int, params: Dict[str, Any],
    models: str, text: str,
) -> Optional[Probe]:
    """Embed the document; None if the embedder is unusable (then: no caching)."""
    identity = embedder.identity()
    if not identity:
        return None
    try:
        vec = embedder.embed([text])[0]
    except embed.EmbedError:
        return None
    scope = hashlib.sha256(json.dumps(
        [task, version, params, models, identity], sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()
    return Probe(scope, numbers_signature(text), len(text), vec)


def lookup(
    conn: sqlite3.Connection, p: Probe, reuse: Callable[[Any, str], Optional[Any]],
    text: str, now: Optional[float] = None,
) -> Optional[Any]:
    """A stored result that may be reused for `text`, adapted to it, or None."""
    now = time.time() if now is None else now
    rows = conn.execute(
        "SELECT id, chars, vec, result FROM semcache"
        " WHERE scope = ? AND numsig = ? AND expires_at > ?",
        (p.scope, p.numsig, now),
    ).fetchall()
    best = None
    for row in rows:
        ratio = max(row["chars"], p.chars) / max(1, min(row["chars"], p.chars))
        if ratio > LENGTH_RATIO:
            continue
        sim = embed.cosine(p.vec, embed.unpack(row["vec"]))
        if sim >= threshold() and (best is None or sim > best[0]):
            best = (sim, row)
    if best is None:
        return None
    sim, row = best
    adapted = reuse(json.loads(row["result"]), text)
    if adapted is None:
        return None
    conn.execute("UPDATE semcache SET hits = hits + 1 WHERE id = ?", (row["id"],))
    adapted["reused"] = {"similarity": round(sim, 4), "entry": row["id"]}
    return adapted


def store(
    conn: sqlite3.Connection, p: Probe, task: str, result: Any,
    ttl_seconds: float, now: Optional[float] = None,
) -> None:
    now = time.time() if now is None else now
    conn.execute(
        "INSERT INTO semcache (task, scope, numsig, chars, vec, result,"
        " created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (task, p.scope, p.numsig, p.chars, embed.pack(p.vec),
         json.dumps(result), now, now + ttl_seconds),
    )
    conn.execute(
        "DELETE FROM semcache WHERE id NOT IN"
        " (SELECT id FROM semcache ORDER BY id DESC LIMIT ?)", (MAX_ENTRIES,)
    )


def purge_expired(conn: sqlite3.Connection, now: Optional[float] = None) -> int:
    now = time.time() if now is None else now
    return conn.execute(
        "DELETE FROM semcache WHERE expires_at <= ?", (now,)
    ).rowcount


def stats(conn: sqlite3.Connection) -> Dict[str, int]:
    row = conn.execute(
        "SELECT COUNT(*) AS n, COALESCE(SUM(hits), 0) AS h FROM semcache"
    ).fetchone()
    return {"entries": row["n"], "hits": row["h"]}
