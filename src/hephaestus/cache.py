"""The exact-match result cache.

If the same task runs on the same input with the same parameters, the stored
result is returned instead of running the task again. The cache lives in the
same SQLite file as the queue (table `cache`, created in jobs.connect).

What is stored: a hash key, the task name and the result. The input text is
never stored here; it is only hashed into the key. Every entry expires, and
expired entries are never returned.

The key includes the task version, so changing a task's prompt or logic and
bumping its version makes all old results unreachable.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from typing import Any, Dict, Optional, Tuple


def make_key(
    task: str,
    version: int,
    params: Dict[str, Any],
    text: str,
    model: str = "",
) -> str:
    """A stable hash of everything that can change a task's result."""
    payload = json.dumps(
        {
            "task": task,
            "version": version,
            "model": model,
            "params": params,
            "text": text,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get(
    conn: sqlite3.Connection, key: str, now: Optional[float] = None
) -> Tuple[bool, Any]:
    """Look a result up. Returns (hit, value); a stored None is still a hit."""
    now = time.time() if now is None else now
    row = conn.execute(
        "SELECT result FROM cache WHERE key = ? AND expires_at > ?", (key, now)
    ).fetchone()
    if row is None:
        return False, None
    conn.execute("UPDATE cache SET hits = hits + 1 WHERE key = ?", (key,))
    return True, json.loads(row["result"])


def put(
    conn: sqlite3.Connection,
    key: str,
    task: str,
    value: Any,
    ttl_seconds: float,
    now: Optional[float] = None,
) -> None:
    """Store a result for ttl_seconds, replacing any older entry for the key."""
    now = time.time() if now is None else now
    conn.execute(
        "INSERT OR REPLACE INTO cache"
        " (key, task, result, created_at, expires_at, hits)"
        " VALUES (?, ?, ?, ?, ?, 0)",
        (key, task, json.dumps(value), now, now + ttl_seconds),
    )


def purge_expired(conn: sqlite3.Connection, now: Optional[float] = None) -> int:
    """Delete expired entries. Returns how many were removed."""
    now = time.time() if now is None else now
    cur = conn.execute("DELETE FROM cache WHERE expires_at <= ?", (now,))
    return cur.rowcount


def clear(conn: sqlite3.Connection, task: Optional[str] = None) -> int:
    """Delete all entries, or only those of one task. Returns how many."""
    if task is None:
        cur = conn.execute("DELETE FROM cache")
    else:
        cur = conn.execute("DELETE FROM cache WHERE task = ?", (task,))
    return cur.rowcount


def stats(conn: sqlite3.Connection) -> Dict[str, int]:
    """Number of entries and the total number of cache hits so far."""
    row = conn.execute(
        "SELECT COUNT(*) AS entries, COALESCE(SUM(hits), 0) AS hits FROM cache"
    ).fetchone()
    return {"entries": row["entries"], "hits": row["hits"]}
