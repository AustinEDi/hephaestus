# Hephaestus

A local LLM job service for small devices (built for a phone in Termux). Other
programs submit text jobs to a queue; one worker runs them one at a time.
Nothing talks to a model yet: this is step 1, the queue, the client library
and the worker, tested with two dummy tasks.

## Install

    pip install -e ".[dev]"

No runtime dependencies: only the Python standard library (sqlite3).

## Run the worker

    hephaestus-worker            # runs until Ctrl+C
    hephaestus-worker --once     # process what is queued, then exit

Run only one worker. If it stops mid-job, that job is retried at the next
start (at most 3 attempts, then it is marked failed).

## Use it from another program

    from hephaestus import Client

    with Client("sernet") as hep:
        job_id = hep.submit("count_words", "one two three")
        job = hep.wait(job_id, timeout=60)
        print(job.status, job.result)   # done {'words': 3, 'chars': 13}

Dummy tasks in step 1: `echo` and `count_words`.

## How it behaves

- **One SQLite file**, default `~/.hephaestus/hephaestus.db` (override with the
  `HEPHAESTUS_DB` environment variable or `--db`). Keep it in the Debian home,
  not on `/sdcard`.
- **Fair queue**: programs take turns, so one busy program cannot starve the
  others. Priority orders jobs inside one program only.
- **A failing task never stops the worker**: the job is marked failed with the
  error text and the worker carries on.
- **Logs never contain input text**, only job id, program, task and status.

## Layout

    src/hephaestus/jobs.py     the queue (SQLite table, claim, recover)
    src/hephaestus/client.py   what other programs import
    src/hephaestus/worker.py   the loop that runs jobs
    src/hephaestus/tasks.py    task registry (dummy tasks for now)
    tests/                     pytest

## Build steps

1. Queue, client library, worker with dummy tasks (this step)
2. Exact cache with expiry
3. Chunker, regex and normalizer workers, redactor
4. Engine interface with one small model
5. `extract` with verifier and grounding check
6. `summarize` with map-reduce, `classify`, `ask_document`, `compare`
7. Two-tier routing and escalation
8. Semantic cache, entity matcher, job-log chat
9. Laptop profile
