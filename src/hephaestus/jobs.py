"""The job queue, and the one SQLite file everything is stored in.

Every other part of Hephaestus builds on this module. It knows nothing about
models or tasks, only about jobs and their status. All tables of the database
(jobs, the result cache, the semantic cache, the entity registry) are created
here, in `connect`.

Status flow:  queued -> running -> done | failed
              queued -> running -> escalate -> running -> done | failed
"escalate" parks a job whose result from the small model failed its checks; the
worker retries it with the bigger model once no queued jobs are left, so the
two models are not swapped in and out for every job.

Fairness: programs take turns. Each time a job is claimed, the program that was
served longest ago goes next. Priority only orders jobs inside one program.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

QUEUED = "queued"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
ESCALATE = "escalate"  # small model failed its checks; waits for the big one

# A job that was running when the worker stopped is retried, but only this
# many times, so a job that crashes the worker cannot loop forever.
MAX_ATTEMPTS = 3

SCHEMA_VERSION = 4

# Finished jobs keep their text this long; see scrub_old.
DEFAULT_RETENTION_DAYS = 90

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    program     TEXT    NOT NULL,
    task        TEXT    NOT NULL,
    input       TEXT    NOT NULL,
    params      TEXT    NOT NULL DEFAULT '{}',
    priority    INTEGER NOT NULL DEFAULT 0,
    status      TEXT    NOT NULL DEFAULT 'queued',
    attempts    INTEGER NOT NULL DEFAULT 0,
    claim_seq   INTEGER,
    result      TEXT,
    error       TEXT,
    no_cache    INTEGER NOT NULL DEFAULT 0,
    cache_hit   INTEGER NOT NULL DEFAULT 0,
    created_at  REAL    NOT NULL,
    started_at  REAL,
    finished_at REAL,
    scrubbed_at REAL
);
CREATE INDEX IF NOT EXISTS jobs_pick ON jobs (status, program, priority, id);

CREATE TABLE IF NOT EXISTS cache (
    key        TEXT    PRIMARY KEY,
    task       TEXT    NOT NULL,
    result     TEXT    NOT NULL,
    created_at REAL    NOT NULL,
    expires_at REAL    NOT NULL,
    hits       INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS cache_expires ON cache (expires_at);

CREATE TABLE IF NOT EXISTS semcache (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    task       TEXT    NOT NULL,
    scope      TEXT    NOT NULL,
    numsig     TEXT    NOT NULL,
    chars      INTEGER NOT NULL,
    vec        BLOB    NOT NULL,
    result     TEXT    NOT NULL,
    created_at REAL    NOT NULL,
    expires_at REAL    NOT NULL,
    hits       INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS semcache_lookup ON semcache (scope, numsig);

CREATE TABLE IF NOT EXISTS entities (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    kind       TEXT    NOT NULL,
    name       TEXT    NOT NULL,
    key        TEXT    NOT NULL,
    vec        BLOB,
    created_at REAL    NOT NULL,
    UNIQUE (kind, key)
);
"""

# Pick the next job: the program served longest ago first (never served = 0),
# then highest priority, then oldest job.
_PICK_NEXT = """
SELECT j.id
FROM jobs j
JOIN (
    SELECT q.program AS program, COALESCE(MAX(a.claim_seq), 0) AS last_seq
    FROM (SELECT DISTINCT program FROM jobs WHERE status = 'queued') q
    LEFT JOIN jobs a ON a.program = q.program
    GROUP BY q.program
) p ON p.program = j.program
WHERE j.status = 'queued'
ORDER BY p.last_seq ASC, j.priority DESC, j.id ASC
LIMIT 1
"""


@dataclass
class Job:
    id: int
    program: str
    task: str
    input: str
    params: Dict[str, Any]
    priority: int
    status: str
    attempts: int
    result: Any
    error: Optional[str]
    created_at: float
    started_at: Optional[float]
    finished_at: Optional[float]
    no_cache: bool
    cache_hit: bool
    scrubbed: bool = False  # input and result were blanked (retention)


def default_db_path() -> Path:
    """$HEPHAESTUS_DB if set, else ~/.hephaestus/hephaestus.db.

    Keep the database inside the Debian home, not on /sdcard: SQLite's
    write-ahead log is unreliable on shared storage.
    """
    env = os.environ.get("HEPHAESTUS_DB")
    if env:
        return Path(env)
    return Path.home() / ".hephaestus" / "hephaestus.db"


def connect(path: Optional[os.PathLike] = None) -> sqlite3.Connection:
    """Open (and if needed create) the queue database."""
    db_path = Path(path) if path is not None else default_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    # Overwrite deleted content on disk, so scrubbed text is really gone.
    conn.execute("PRAGMA secure_delete=ON")
    _ensure_schema(conn)
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        raise RuntimeError(
            f"database schema version {version} is newer than this "
            f"Hephaestus ({SCHEMA_VERSION}); update Hephaestus"
        )
    conn.executescript(_SCHEMA)  # a fresh database gets the newest shape
    if version == 1:
        _migrate_1_to_2(conn)
    if version < 3:
        _migrate_2_to_3(conn)
    if version < SCHEMA_VERSION:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def _migrate_1_to_2(conn: sqlite3.Connection) -> None:
    """Step 2 added two columns to jobs (the cache table is created above)."""
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
    for column in ("no_cache", "cache_hit"):
        if column not in existing:
            conn.execute(
                f"ALTER TABLE jobs ADD COLUMN {column} INTEGER NOT NULL DEFAULT 0"
            )


def _migrate_2_to_3(conn: sqlite3.Connection) -> None:
    """Step 5 added jobs.scrubbed_at (when a job's text was blanked)."""
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
    if "scrubbed_at" not in existing:
        conn.execute("ALTER TABLE jobs ADD COLUMN scrubbed_at REAL")


@contextmanager
def _write(conn: sqlite3.Connection) -> Iterator[None]:
    """One write transaction: takes the write lock now, commits or rolls back."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def _to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        program=row["program"],
        task=row["task"],
        input=row["input"],
        params=json.loads(row["params"]),
        priority=row["priority"],
        status=row["status"],
        attempts=row["attempts"],
        result=None if row["result"] is None else json.loads(row["result"]),
        error=row["error"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        no_cache=bool(row["no_cache"]),
        cache_hit=bool(row["cache_hit"]),
        scrubbed=row["scrubbed_at"] is not None,
    )


def submit(
    conn: sqlite3.Connection,
    program: str,
    task: str,
    text: str,
    params: Optional[Dict[str, Any]] = None,
    priority: int = 0,
    no_cache: bool = False,
) -> int:
    """Add a job to the queue and return its id.

    With no_cache=True the result is neither read from nor written to the
    cache (use it for sensitive content).
    """
    if not isinstance(program, str) or not program.strip():
        raise ValueError("program must be a non-empty string")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string")
    if not isinstance(text, str):
        raise ValueError("input must be text (str)")
    params_json = json.dumps(params or {})  # TypeError if not JSON-serialisable
    cur = conn.execute(
        "INSERT INTO jobs (program, task, input, params, priority, status,"
        " no_cache, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (program.strip(), task.strip(), text, params_json, int(priority),
         QUEUED, int(bool(no_cache)), time.time()),
    )
    return int(cur.lastrowid)


def get(conn: sqlite3.Connection, job_id: int) -> Optional[Job]:
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return None if row is None else _to_job(row)


def claim_next(conn: sqlite3.Connection) -> Optional[Job]:
    """Take the next job (fair across programs) and mark it running.

    Returns None when nothing is queued.
    """
    with _write(conn):
        row = conn.execute(_PICK_NEXT).fetchone()
        if row is None:
            return None
        seq = conn.execute(
            "SELECT COALESCE(MAX(claim_seq), 0) + 1 FROM jobs"
        ).fetchone()[0]
        conn.execute(
            "UPDATE jobs SET status = ?, attempts = attempts + 1,"
            " claim_seq = ?, started_at = ? WHERE id = ?",
            (RUNNING, seq, time.time(), row["id"]),
        )
    return get(conn, row["id"])


def finish(
    conn: sqlite3.Connection,
    job_id: int,
    result: Any,
    cache_hit: bool = False,
) -> None:
    """Store a result and mark the job done.

    cache_hit records that the result came from the cache, not from running
    the task. Raises TypeError if the result cannot be stored as JSON; the job
    is left untouched so the caller can fail it instead.
    """
    payload = json.dumps(result)
    conn.execute(
        "UPDATE jobs SET status = ?, result = ?, error = NULL, cache_hit = ?,"
        " finished_at = ? WHERE id = ? AND status = ?",
        (DONE, payload, int(cache_hit), time.time(), job_id, RUNNING),
    )


def park(conn: sqlite3.Connection, job_id: int, result: Any) -> None:
    """Keep the small model's result and queue the job for the bigger model."""
    payload = json.dumps(result)
    conn.execute(
        "UPDATE jobs SET status = ?, result = ? WHERE id = ? AND status = ?",
        (ESCALATE, payload, job_id, RUNNING),
    )


def claim_escalation(conn: sqlite3.Connection) -> Optional[Job]:
    """Take the oldest parked job and mark it running again (None if none)."""
    with _write(conn):
        row = conn.execute(
            "SELECT id FROM jobs WHERE status = ? ORDER BY id LIMIT 1", (ESCALATE,)
        ).fetchone()
        if row is None:
            return None
        conn.execute(
            "UPDATE jobs SET status = ?, attempts = attempts + 1,"
            " started_at = ? WHERE id = ?",
            (RUNNING, time.time(), row["id"]),
        )
    return get(conn, row["id"])


def fail(conn: sqlite3.Connection, job_id: int, error: str) -> None:
    conn.execute(
        "UPDATE jobs SET status = ?, error = ?, finished_at = ?"
        " WHERE id = ? AND status = ?",
        (FAILED, error, time.time(), job_id, RUNNING),
    )


def recover(conn: sqlite3.Connection) -> int:
    """Handle jobs left 'running' by a worker that stopped mid-job.

    Call once when the worker starts (there is only ever one worker). Jobs
    with attempts left go back to the queue; the rest are marked failed.
    Returns how many were requeued.
    """
    with _write(conn):
        conn.execute(
            "UPDATE jobs SET status = ?, error = ?, finished_at = ?"
            " WHERE status = ? AND attempts >= ?",
            (FAILED,
             f"gave up after {MAX_ATTEMPTS} attempts (worker stopped mid-job)",
             time.time(), RUNNING, MAX_ATTEMPTS),
        )
        cur = conn.execute(
            "UPDATE jobs SET status = ? WHERE status = ?", (QUEUED, RUNNING)
        )
        return cur.rowcount


def counts(conn: sqlite3.Connection) -> Dict[str, int]:
    """Number of jobs per status (every status always present)."""
    out = {QUEUED: 0, RUNNING: 0, ESCALATE: 0, DONE: 0, FAILED: 0}
    rows = conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")
    for row in rows:
        out[row["status"]] = row["n"]
    return out


def scrub_old(conn: sqlite3.Connection, days: float = DEFAULT_RETENTION_DAYS) -> int:
    """Blank the input and result of finished jobs older than `days` days.

    The record itself stays (id, program, task, params, status, error, times,
    cache_hit) so the audit trail and stats survive; only the client text goes.
    Queued and running jobs are never touched. days <= 0 does nothing (keep
    everything). Returns how many jobs were scrubbed.
    """
    if days <= 0:
        return 0
    now = time.time()
    with _write(conn):
        cur = conn.execute(
            "UPDATE jobs SET input = '', result = NULL, scrubbed_at = ?"
            " WHERE status IN (?, ?) AND scrubbed_at IS NULL"
            " AND finished_at IS NOT NULL AND finished_at < ?",
            (now, DONE, FAILED, now - days * 86400),
        )
        return cur.rowcount
