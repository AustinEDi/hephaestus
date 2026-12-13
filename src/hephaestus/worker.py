"""The worker: takes jobs from the queue one at a time and runs them.

Run it with:   hephaestus-worker      (or: python -m hephaestus.worker)

There must only ever be one worker process. If it stops in the middle of a
job (crash, Android killing Termux, Ctrl+C), that job is picked up again the
next time the worker starts.

Logs contain job ids, program, task and status only, never the input text.
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import sys
import time
from typing import List, Optional

from hephaestus import cache, engine, jobs, tasks

log = logging.getLogger("hephaestus.worker")

PURGE_EVERY = 3600.0  # seconds between cleanups (expired cache, old job text)


def _execute(conn: sqlite3.Connection, job: jobs.Job) -> None:
    """Run one claimed job and record its outcome. Never raises for a bad task."""
    task = tasks.get(job.task)
    if task is None:
        jobs.fail(conn, job.id, f"unknown task: {job.task}")
        return

    use_cache = not job.no_cache and task.ttl_seconds > 0
    key = ""
    if use_cache:
        # A result depends on the model that made it: include the model in the
        # key, and do not use the cache at all if the model is unknown.
        model = engine.get_engine().identity() if task.model else ""
        use_cache = bool(model) or not task.model
    if use_cache:
        key = cache.make_key(
            job.task, task.version, job.params, job.input, model
        )
        hit, value = cache.get(conn, key)
        if hit:
            jobs.finish(conn, job.id, value, cache_hit=True)
            return

    try:
        result = task.func(job.input, job.params)
    except Exception as exc:  # a failing task must never stop the worker
        jobs.fail(conn, job.id, f"{type(exc).__name__}: {exc}")
        return
    try:
        jobs.finish(conn, job.id, result)
    except (TypeError, ValueError) as exc:
        jobs.fail(conn, job.id, f"result is not JSON-serialisable: {exc}")
        return
    if use_cache:  # only successful results are ever cached
        cache.put(conn, key, job.task, result, task.ttl_seconds)


def run_one(conn: sqlite3.Connection) -> bool:
    """Process the next queued job. Returns False if the queue was empty."""
    job = jobs.claim_next(conn)
    if job is None:
        return False
    started = time.monotonic()
    _execute(conn, job)
    final = jobs.get(conn, job.id)
    log.info(
        "job %s [%s/%s] %s%s in %.2fs",
        job.id, job.program, job.task, final.status if final else "?",
        " (cached)" if final and final.cache_hit else "",
        time.monotonic() - started,
    )
    return True


def _purge(conn: sqlite3.Connection, retention_days: float) -> None:
    removed = cache.purge_expired(conn)
    if removed:
        log.info("removed %d expired cache entries", removed)
    scrubbed = jobs.scrub_old(conn, retention_days)
    if scrubbed:
        log.info("blanked the text of %d job(s) older than %g days",
                 scrubbed, retention_days)


def run(
    db_path: Optional[os.PathLike] = None,
    poll: float = 1.0,
    stop_when_idle: bool = False,
    retention_days: float = jobs.DEFAULT_RETENTION_DAYS,
) -> int:
    """Process jobs until stopped. Returns how many jobs were processed.

    Finished jobs older than retention_days lose their input and result text
    (0 = keep forever); this runs at start and then hourly.
    """
    conn = jobs.connect(db_path)
    requeued = jobs.recover(conn)
    if requeued:
        log.info("recovered %d job(s) left running by the last worker", requeued)
    _purge(conn, retention_days)
    last_purge = time.monotonic()
    processed = 0
    try:
        while True:
            if time.monotonic() - last_purge >= PURGE_EVERY:
                _purge(conn, retention_days)
                last_purge = time.monotonic()
            if run_one(conn):
                processed += 1
                continue
            if stop_when_idle:
                break
            time.sleep(poll)
    except KeyboardInterrupt:
        log.info("stopped; a job interrupted mid-run is retried at next start")
    finally:
        conn.close()
    return processed


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hephaestus-worker",
        description="Run the Hephaestus job worker.",
    )
    parser.add_argument(
        "--db",
        help="SQLite file (default: $HEPHAESTUS_DB or ~/.hephaestus/hephaestus.db)",
    )
    parser.add_argument(
        "--poll", type=float, default=1.0,
        help="seconds to sleep when the queue is empty (default 1.0)",
    )
    parser.add_argument(
        "--once", action="store_true",
        help="process what is queued, then exit",
    )
    parser.add_argument(
        "--retention-days", type=float,
        default=float(os.environ.get(
            "HEPHAESTUS_RETENTION_DAYS", jobs.DEFAULT_RETENTION_DAYS)),
        help="blank the text of finished jobs after this many days "
             "(default 90, 0 = keep forever)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args.db, poll=args.poll, stop_when_idle=args.once,
        retention_days=args.retention_days)
    return 0


if __name__ == "__main__":
    sys.exit(main())
