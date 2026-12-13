"""The worker: takes jobs from the queue one at a time and runs them.

Run it with:   hephaestus-worker      (or: python -m hephaestus.worker)

There must only ever be one worker process. If it stops in the middle of a
job (crash, Android killing Termux, Ctrl+C), that job is picked up again the
next time the worker starts.

Two models (optional): every job is tried on the small model first. If its
result fails the task's own checks and a bigger model is configured, the job is
parked and retried on the bigger model only when no queued jobs are left, so
the two models are not swapped in and out for each job.

Logs contain job ids, program, task and status only, never the input text.
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import sys
import time
from typing import Any, List, Optional

from hephaestus import cache, embed, engine, jobs, semcache, tasks

log = logging.getLogger("hephaestus.worker")

PURGE_EVERY = 3600.0  # seconds between cleanups (expired cache, old job text)


def _route(result: Any, tier: str, escalated: bool, ok: bool, note: str = "") -> Any:
    """Record in the result which model answered and whether it passed checks."""
    if isinstance(result, dict):
        route = {"tier": tier, "escalated": escalated, "ok": ok}
        if note:
            route["note"] = note
        result = {**result, "route": route}
    return result


def _execute(conn: sqlite3.Connection, job: jobs.Job, tier: str = "A") -> None:
    """Run one claimed job and record its outcome. Never raises for a bad task.

    Tier "A" is the normal path. If the result fails the task's check and a
    bigger model (tier "B") is configured, the job is parked, not finished; the
    worker retries it on tier B when the queue is empty (`run_escalation`).
    A job claimed from the parked state runs on tier B and always finishes.
    """
    task = tasks.get(job.task)
    if task is None:
        jobs.fail(conn, job.id, f"unknown task: {job.task}")
        return

    use_cache = not job.no_cache and task.ttl_seconds > 0
    key = ""
    model = ""
    if use_cache:
        # A result depends on the models that may answer: they are part of the
        # key, and the cache is not used at all if a model is unknown.
        model = engine.routing_identity() if task.model else ""
        use_cache = bool(model) or not task.model
    if use_cache:
        key = cache.make_key(
            job.task, task.version, job.params, job.input, model
        )
        hit, value = cache.get(conn, key)
        if hit:
            jobs.finish(conn, job.id, value, cache_hit=True)
            return

    # Semantic cache: a near-copy of a document already done (see semcache.py).
    probe = None
    embedder = embed.get_embedder() if use_cache and task.reuse else None
    if embedder is not None:
        probe = semcache.probe(
            embedder, job.task, task.version, job.params, model, job.input
        )
        if probe is not None and tier == engine.TIER_A:
            reused = semcache.lookup(conn, probe, task.reuse, job.input)
            if reused is not None:
                jobs.finish(conn, job.id, reused, cache_hit=True)
                return

    parked = job.result if tier == engine.TIER_B else None
    try:
        token = tasks.current_conn.set(conn)
        try:
            with engine.use_tier(tier):
                result = task.func(job.input, job.params)
        finally:
            tasks.current_conn.reset(token)
    except Exception as exc:  # a failing task must never stop the worker
        if parked is not None:  # the bigger model failed: keep the first answer
            note = f"escalation failed ({type(exc).__name__}); first answer kept"
            result = _route(parked, engine.TIER_A, False, False, note)
            jobs.finish(conn, job.id, result)
            return
        jobs.fail(conn, job.id, f"{type(exc).__name__}: {exc}")
        return

    ok = False
    if task.model and task.check is not None:
        ok = bool(task.check(result))
        if not ok and tier == engine.TIER_A and engine.has_tier_b():
            try:
                jobs.park(conn, job.id, result)
            except (TypeError, ValueError) as exc:
                jobs.fail(conn, job.id, f"result is not JSON-serialisable: {exc}")
            return
        result = _route(result, tier, tier == engine.TIER_B, ok)
    try:
        jobs.finish(conn, job.id, result)
    except (TypeError, ValueError) as exc:
        jobs.fail(conn, job.id, f"result is not JSON-serialisable: {exc}")
        return
    if use_cache:  # only finished, successful results are ever cached
        cache.put(conn, key, job.task, result, task.ttl_seconds)
        if probe is not None and ok:  # and only checked ones go to the semantic cache
            semcache.store(conn, probe, job.task, result, task.ttl_seconds)


def _log(job: jobs.Job, conn: sqlite3.Connection, started: float, tag: str) -> None:
    final = jobs.get(conn, job.id)
    log.info(
        "job %s [%s/%s] %s%s%s in %.2fs",
        job.id, job.program, job.task, final.status if final else "?",
        " (cached)" if final and final.cache_hit else "", tag,
        time.monotonic() - started,
    )


def run_one(conn: sqlite3.Connection) -> bool:
    """Process the next queued job. Returns False if the queue was empty."""
    job = jobs.claim_next(conn)
    if job is None:
        return False
    started = time.monotonic()
    _execute(conn, job)
    _log(job, conn, started, "")
    return True


def run_escalation(conn: sqlite3.Connection) -> bool:
    """Retry one parked job on the bigger model. False if none is parked."""
    job = jobs.claim_escalation(conn)
    if job is None:
        return False
    started = time.monotonic()
    _execute(conn, job, tier=engine.TIER_B)
    _log(job, conn, started, " [tier B]")
    return True


def _purge(conn: sqlite3.Connection, retention_days: float) -> None:
    removed = cache.purge_expired(conn)
    if removed:
        log.info("removed %d expired cache entries", removed)
    gone = semcache.purge_expired(conn)
    if gone:
        log.info("removed %d expired semantic cache entries", gone)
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
            if run_one(conn) or run_escalation(conn):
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
