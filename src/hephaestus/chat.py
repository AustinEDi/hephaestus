"""Job-log chat: ask the job database what happened, from a terminal.

    hephaestus-chat                       # interactive
    hephaestus-chat -c "failed today"     # one command, then exit

Typed commands read the stored job records and print facts; no model is
involved, so the answers are exact:

    queue                  what is waiting, running, or parked for the big model
    failed [today]         failed jobs (newest first)
    jobs <program> [N]     the latest N jobs of one program (default 10)
    job 42 [full]          one job in detail ("full" also prints its result)
    why 42                 why job 42 ended the way it did
    stats                  counts, speed, escalation and cache numbers
    entities [kind]        names in the entity registry
    ask: <question>        a free question, answered by a normal ask_document job
                           over the job records; it cites the job numbers used
    help, quit

Read-only: the chat never changes a job. The one thing it writes is the job for
an `ask:` question. Client text is never printed (only its length); results are
printed only with `job N full`. The context given to `ask:` holds job metadata
only (ids, programs, tasks, statuses, errors, check outcomes), never the text of
a document or an extracted value.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional

from hephaestus import entities, jobs, semcache

CONTEXT_JOBS = 120
_ID = re.compile(r"^#?(\d+)$")

HELP = __doc__.split("Typed commands", 1)[1].split("Read-only", 1)[0]


# --- formatting helpers -------------------------------------------------------


def _clock(ts: Optional[float]) -> str:
    if not ts:
        return "-"
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def _secs(job: sqlite3.Row) -> str:
    if job["started_at"] and job["finished_at"]:
        return f"{job['finished_at'] - job['started_at']:.0f}s"
    return "-"


def _result(row: sqlite3.Row) -> Optional[Dict[str, Any]]:
    if row["result"] is None:
        return None
    value = json.loads(row["result"])
    return value if isinstance(value, dict) else None


def _route(row: sqlite3.Row) -> Optional[Dict[str, Any]]:
    result = _result(row)
    return result.get("route") if result else None


def _line(row: sqlite3.Row) -> str:
    parts = [f"#{row['id']}", row["program"], row["task"], row["status"]]
    route = _route(row)
    if route:
        parts.append(f"tier {route['tier']}" + (" (escalated)" if route["escalated"]
                                                 else ""))
        if not route["ok"]:
            parts.append("NEEDS REVIEW")
    if row["cache_hit"]:
        parts.append("cached")
    if row["scrubbed_at"]:
        parts.append("text removed")
    parts.append(_secs(row))
    if row["error"]:
        parts.append("- " + row["error"][:100])
    return "  ".join(parts)


def _job_id(arg: str) -> int:
    m = _ID.match(arg.strip())
    if not m:
        raise ValueError("give a job number, for example: job 42")
    return int(m.group(1))


def _fetch(conn: sqlite3.Connection, job_id: int) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if row is None:
        raise ValueError(f"there is no job #{job_id}")
    return row


# --- explaining a job ---------------------------------------------------------


def _check_failures(task: str, result: Dict[str, Any]) -> List[str]:
    """Which of a result's own checks did not pass (plain sentences)."""
    out: List[str] = []
    if task == "extract":
        for name in result.get("missing", []):
            out.append(f"required field '{name}' was not found")
        for name, e in result.get("fields", {}).items():
            if e.get("reason") and e["reason"] != "not found":
                out.append(f"field '{name}' was rejected: {e['reason']}")
    elif task == "classify":
        if not result.get("confident"):
            out.append(result.get("reason") or "the classification was not confident")
    elif task == "summarize":
        if result.get("unsupported_numbers"):
            nums = ", ".join(result["unsupported_numbers"])
            out.append(f"the summary has numbers that are not in the text: {nums}")
        if result.get("cut_off"):
            out.append("the model's answer was cut off")
    elif task == "ask_document":
        if not result.get("supported"):
            out.append(result.get("reason") or "the answer was not supported")
    return out


def explain(row: sqlite3.Row) -> List[str]:
    """Why a job ended the way it did, from its stored record."""
    lines = [f"Job #{row['id']} ({row['program']}/{row['task']}) is {row['status']}."]
    if row["status"] == jobs.QUEUED:
        lines.append("It is waiting its turn in the queue.")
    elif row["status"] == jobs.RUNNING:
        lines.append(f"It is running now (attempt {row['attempts']}).")
    elif row["status"] == jobs.ESCALATE:
        lines.append("The small model's answer failed its checks. The job is "
                     "parked and will be retried on the bigger model when the "
                     "queue is empty.")
    elif row["status"] == jobs.FAILED:
        error = row["error"] or "no error was recorded"
        lines.append(f"It failed: {error}")
        if "cannot reach the model server" in error:
            lines.append("Hint: the model server is not running or not reachable.")
        elif "gave up after" in error:
            lines.append("Hint: the worker stopped during this job several times.")
        elif "unknown task" in error:
            lines.append("Hint: no task with that name exists in this version.")
        elif "params" in error or "required" in error:
            lines.append("Hint: the job was submitted with missing or bad parameters.")
    result = _result(row)
    if row["status"] == jobs.DONE:
        if row["cache_hit"]:
            reused = result.get("reused") if result else None
            if reused:
                lines.append("The answer was reused from a near-identical document "
                             f"(similarity {reused['similarity']}), after checking "
                             "its values are in this document. No model ran.")
            else:
                lines.append("The answer came from the cache. No model ran.")
        route = result.get("route") if result else None
        if route:
            if route["escalated"]:
                lines.append("The small model's answer failed its checks, so the "
                             "bigger model answered.")
            elif route.get("note"):
                lines.append(f"Note: {route['note']}.")
            if route["ok"]:
                lines.append("Its checks passed.")
            else:
                lines.append("Its checks did NOT pass; treat it as needing review:")
                for failure in _check_failures(row["task"], result):
                    lines.append(f"  - {failure}")
    if row["scrubbed_at"]:
        lines.append(f"Its text and result were removed on {_clock(row['scrubbed_at'])}"
                     " by the retention rule; the record stays.")
    return lines


# --- commands -----------------------------------------------------------------


def cmd_queue(conn: sqlite3.Connection, args: str) -> str:
    counts = jobs.counts(conn)
    lines = [f"queued {counts['queued']}, running {counts['running']}, "
             f"parked for the big model {counts['escalate']}, "
             f"done {counts['done']}, failed {counts['failed']}"]
    rows = conn.execute(
        "SELECT * FROM jobs WHERE status IN (?, ?, ?) ORDER BY id LIMIT 15",
        (jobs.QUEUED, jobs.RUNNING, jobs.ESCALATE)).fetchall()
    now = time.time()
    for row in rows:
        waited = int((now - row["created_at"]) // 60)
        lines.append(f"  #{row['id']}  {row['program']}  {row['task']}  "
                     f"{row['status']}  waiting {waited} min")
    return "\n".join(lines)


def cmd_failed(conn: sqlite3.Connection, args: str) -> str:
    today = args.strip().lower() == "today"
    if args.strip() and not today:
        raise ValueError("usage: failed [today]")
    since = 0.0
    if today:
        t = time.localtime()
        since = time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0, 0, 0, -1))
    rows = conn.execute(
        "SELECT * FROM jobs WHERE status = ? AND COALESCE(finished_at, 0) >= ?"
        " ORDER BY id DESC LIMIT 20", (jobs.FAILED, since)).fetchall()
    if not rows:
        return "No failed jobs" + (" today." if today else ".")
    return "\n".join(_line(r) for r in rows)


def cmd_jobs(conn: sqlite3.Connection, args: str) -> str:
    parts = args.split()
    if not parts or len(parts) > 2:
        raise ValueError("usage: jobs <program> [N]")
    limit = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 10
    rows = conn.execute(
        "SELECT * FROM jobs WHERE program = ? ORDER BY id DESC LIMIT ?",
        (parts[0], min(limit, 100))).fetchall()
    return "\n".join(_line(r) for r in rows) if rows else f"No jobs for {parts[0]}."


def cmd_job(conn: sqlite3.Connection, args: str) -> str:
    parts = args.split()
    if not parts:
        raise ValueError("usage: job <number> [full]")
    row = _fetch(conn, _job_id(parts[0]))
    lines = [_line(row),
             f"  created {_clock(row['created_at'])}, attempts {row['attempts']}, "
             f"priority {row['priority']}, input {len(row['input'])} characters"]
    params = row["params"]
    if params and params != "{}":
        lines.append("  params: " + params[:200])
    if len(parts) > 1 and parts[1] == "full":
        lines.append("  result: " + (row["result"] or "(none)"))
    return "\n".join(lines)


def cmd_why(conn: sqlite3.Connection, args: str) -> str:
    return "\n".join(explain(_fetch(conn, _job_id(args))))


def cmd_stats(conn: sqlite3.Connection, args: str) -> str:
    c = jobs.counts(conn)
    lines = [f"jobs: {sum(c.values())} total - " + ", ".join(
        f"{k} {v}" for k, v in c.items())]
    day = time.time() - 86400
    rows = conn.execute(
        "SELECT * FROM jobs WHERE status IN (?, ?) AND finished_at >= ?",
        (jobs.DONE, jobs.FAILED, day)).fetchall()
    lines.append(f"last 24 hours: {len(rows)} finished")
    by_task: Dict[str, List[float]] = {}
    for r in rows:
        if r["started_at"] and r["finished_at"] and not r["cache_hit"]:
            by_task.setdefault(r["task"], []).append(
                r["finished_at"] - r["started_at"])
    for task, times in sorted(by_task.items()):
        average = sum(times) / len(times)
        lines.append(f"  {task}: {len(times)} run, average {average:.1f}s")
    routed = [r for r in rows if _route(r)]
    if routed:
        escalated = sum(1 for r in routed if _route(r)["escalated"])
        review = sum(1 for r in routed if not _route(r)["ok"])
        lines.append(f"model jobs with checks: {len(routed)}; "
                     f"escalated to the big model {escalated}; "
                     f"needing review {review}")
    cached = sum(1 for r in rows if r["cache_hit"])
    lines.append(f"answered from a cache: {cached}")
    errors = Counter((r["error"] or "")[:60] for r in rows
                     if r["status"] == jobs.FAILED)
    for error, n in errors.most_common(3):
        lines.append(f"  failed {n}x: {error}")
    sem = semcache.stats(conn)
    lines.append(f"semantic cache: {sem['entries']} entries, {sem['hits']} reuses")
    return "\n".join(lines)


def cmd_entities(conn: sqlite3.Connection, args: str) -> str:
    rows = entities.listing(conn, args.strip() or None)
    if not rows:
        return "The entity registry is empty."
    return "\n".join(f"  {r['id']}  [{r['kind']}]  {r['name']}" for r in rows)


COMMANDS = {
    "queue": cmd_queue, "failed": cmd_failed, "jobs": cmd_jobs, "job": cmd_job,
    "why": cmd_why, "stats": cmd_stats, "entities": cmd_entities,
}


# --- ask: -------------------------------------------------------------------


def build_context(conn: sqlite3.Connection, limit: int = CONTEXT_JOBS) -> str:
    """One line per recent job, metadata only: the document `ask:` reads."""
    rows = conn.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?",
                        (limit,)).fetchall()
    lines = []
    for row in reversed(rows):
        parts = [f"[job {row['id']}]", _clock(row["created_at"]), row["program"],
                 row["task"], f"status {row['status']}"]
        route = _route(row)
        if route:
            parts.append(f"answered by tier {route['tier']}"
                         + (", escalated" if route["escalated"] else ""))
            parts.append("checks passed" if route["ok"] else "checks failed")
            result = _result(row)
            for failure in _check_failures(row["task"], result or {}):
                parts.append(failure)
        if row["cache_hit"]:
            parts.append("answered from cache")
        if row["error"]:
            parts.append("error: " + row["error"][:150])
        parts.append("took " + _secs(row))
        lines.append("; ".join(parts) + ".")
    return "\n".join(lines)


def cite(context: str, start: int, end: int) -> List[int]:
    """Job numbers whose line overlaps context[start:end]."""
    out: List[int] = []
    pos = 0
    for line in context.split("\n"):
        line_end = pos + len(line)
        if pos < end and start < line_end:
            m = re.match(r"\[job (\d+)\]", line)
            if m:
                out.append(int(m.group(1)))
        pos = line_end + 1
    return out


def ask(conn: sqlite3.Connection, db_path: Any, question: str,
        timeout: float = 600.0, runner: Any = None) -> str:
    """Answer a free question from the job records via an ask_document job."""
    from hephaestus import Client

    question = question.strip()
    if not question:
        raise ValueError("usage: ask: <your question>")
    context = build_context(conn)
    if not context:
        return "There are no jobs yet."
    with Client("hephaestus-chat", db_path) as client:
        job_id = client.submit(
            "ask_document", context,
            {"question": question, "chunk_chars": 3000, "top_k": 2},
            no_cache=True,
        )
        if runner is not None:  # tests run the worker here
            runner()
        else:
            print("(waiting for the worker; Ctrl+C to stop waiting)", flush=True)
        job = client.wait(job_id, timeout=timeout)
    if job.status != jobs.DONE:
        return f"The question job failed: {job.error}"
    result = job.result
    if not result.get("answer"):
        return "I could not find that in the job records."
    if not result["supported"]:
        return ("I could not back this up with the job records, so treat it as "
                f"unverified: {result['answer']}")
    evidence = result["evidence"]
    jobs_used = cite(context, evidence["start"], evidence["end"])
    refs = ", ".join(f"#{n}" for n in jobs_used) or "the job list"
    return f"{result['answer']}\n  (from {refs}: \"{evidence['text'][:200]}\")"


# --- the loop -----------------------------------------------------------------


def run_command(conn: sqlite3.Connection, db_path: Any, line: str,
                runner: Any = None) -> Optional[str]:
    """Run one typed line. Returns the text to print, or None to quit."""
    line = line.strip()
    if not line:
        return ""
    lower = line.lower()
    if lower in ("quit", "exit", "q"):
        return None
    if lower in ("help", "?"):
        return HELP.strip("\n")
    try:
        if lower.startswith("ask:") or lower.startswith("ask "):
            return ask(conn, db_path, line[4:].lstrip(": ") if lower.startswith(
                "ask:") else line[4:], runner=runner)
        word, _, rest = line.partition(" ")
        handler = COMMANDS.get(word.lower())
        if handler is None:
            return f"I don't know '{word}'. Type help."
        return handler(conn, rest)
    except (ValueError, TimeoutError) as exc:
        return str(exc)


def _open_readonly(db_path: Any) -> sqlite3.Connection:
    conn = jobs.connect(db_path)
    conn.execute("PRAGMA query_only = ON")
    return conn


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hephaestus-chat", description="Ask the Hephaestus job log.")
    parser.add_argument("--db", help="SQLite file (default: the usual one)")
    parser.add_argument("-c", "--command", help="run one command and exit")
    args = parser.parse_args(argv)
    db_path = args.db if args.db else jobs.default_db_path()
    conn = _open_readonly(db_path)
    if args.command:
        out = run_command(conn, db_path, args.command)
        print(out or "")
        return 0
    print("Hephaestus job log. Type help for commands, quit to leave.")
    while True:
        try:
            line = input("hephaestus> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        out = run_command(conn, db_path, line)
        if out is None:
            return 0
        if out:
            print(out)


if __name__ == "__main__":
    sys.exit(main())
