"""Entity matcher: is this name one we already know?

    match(conn, "company", "ACME Supplies Pty Ltd")
    -> {"decision": "match", "candidates": [{"id": 3, "name": "Acme Supplies (Pty) Ltd",
        "score": 1.0, "reason": "same name after normalizing"}], ...}

The registry is a table of names (per kind: company, person, anything) kept in
the same database. Matching is layered, cheapest first, and each candidate says
why it matched:

  1. same normalized name                      score 1.0
  2. words in common (Jaccard of the words)    score = overlap
  3. meaning, from the embedder (if set up)    score = cosine; never a "match"
                                               on its own when no word is shared

`decision` is "match" (>= 0.95 and a shared word), "possible" (>= 0.85), or
"new". Nothing is ever merged automatically: the caller decides. A name is added
to the registry only when asked (`register`), and only if the decision was "new".
"""

from __future__ import annotations

import re
import sqlite3
import time
from typing import Any, Dict, List, Optional, Set

from hephaestus import embed, normalize

MATCH = 0.95
POSSIBLE = 0.85
SCAN_LIMIT = 20000
_KINDS_OK = re.compile(r"^[a-z][a-z0-9_]{0,29}$")


def check_kind(kind: str) -> str:
    if not isinstance(kind, str) or not _KINDS_OK.match(kind):
        raise ValueError("kind must be lower-case letters, digits or _ (max 30)")
    return kind


def key_of(kind: str, name: str) -> str:
    """The comparison key of a name."""
    if kind == "company":
        return normalize.normalize_company(name) or ""
    return " ".join(re.sub(r"[^\w\s]", " ", name.lower()).split())


def _words(key: str) -> Set[str]:
    return set(key.split())


def match(
    conn: sqlite3.Connection, kind: str, name: str,
    embedder: Optional[embed.Embedder] = None, top: int = 5,
) -> Dict[str, Any]:
    """Candidates from the registry for `name`, best first, and a decision."""
    check_kind(kind)
    key = key_of(kind, name)
    if not key:
        raise ValueError("the name is empty")
    words = _words(key)
    query_vec = None
    if embedder is not None:
        try:
            query_vec = embedder.embed([name])[0]
        except embed.EmbedError:
            query_vec = None
    scored = []
    rows = conn.execute(
        "SELECT id, name, key, vec FROM entities WHERE kind = ?"
        " ORDER BY id DESC LIMIT ?", (kind, SCAN_LIMIT)
    )
    for row in rows:
        shared = words & _words(row["key"])
        if row["key"] == key:
            score, reason = 1.0, "same name after normalizing"
        else:
            union = words | _words(row["key"])
            score, reason = len(shared) / len(union), "words in common"
            stored = embed.unpack(row["vec"]) if row["vec"] is not None else None
            if query_vec is not None and stored and len(stored) == len(query_vec):
                sim = embed.cosine(query_vec, stored)
                if sim > score:
                    score, reason = sim, "similar meaning (embedding)"
        if score >= 0.5:
            scored.append((score, bool(shared) or row["key"] == key, row, reason))
    scored.sort(key=lambda t: (-t[0], t[2]["id"]))
    candidates: List[Dict[str, Any]] = [
        {"id": r["id"], "name": r["name"], "score": round(s, 3), "reason": why}
        for s, _, r, why in scored[:top]
    ]
    decision = "new"
    if scored:
        best_score, has_word, _, _ = scored[0]
        if best_score >= MATCH and has_word:
            decision = "match"
        elif best_score >= POSSIBLE:
            decision = "possible"
    return {"kind": kind, "key": key, "decision": decision,
            "candidates": candidates}


def register(
    conn: sqlite3.Connection, kind: str, name: str,
    embedder: Optional[embed.Embedder] = None,
) -> int:
    """Add a name to the registry (or return the id of the same name)."""
    check_kind(kind)
    key = key_of(kind, name)
    if not key:
        raise ValueError("the name is empty")
    row = conn.execute(
        "SELECT id FROM entities WHERE kind = ? AND key = ?", (kind, key)
    ).fetchone()
    if row:
        return int(row["id"])
    blob = None
    if embedder is not None:
        try:
            blob = embed.pack(embedder.embed([name])[0])
        except embed.EmbedError:
            blob = None
    cur = conn.execute(
        "INSERT INTO entities (kind, name, key, vec, created_at)"
        " VALUES (?, ?, ?, ?, ?)", (kind, name.strip(), key, blob, time.time())
    )
    return int(cur.lastrowid)


def listing(conn: sqlite3.Connection, kind: Optional[str] = None,
            limit: int = 50) -> List[Dict[str, Any]]:
    if kind:
        rows = conn.execute(
            "SELECT id, kind, name FROM entities WHERE kind = ?"
            " ORDER BY id DESC LIMIT ?", (kind, limit))
    else:
        rows = conn.execute(
            "SELECT id, kind, name FROM entities ORDER BY id DESC LIMIT ?",
            (limit,))
    return [dict(r) for r in rows]
