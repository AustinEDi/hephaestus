import sqlite3

import pytest

from hephaestus import cache, jobs

# The jobs table exactly as step 1 created it (schema version 1).
V1_JOBS_TABLE = """
CREATE TABLE jobs (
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
    created_at  REAL    NOT NULL,
    started_at  REAL,
    finished_at REAL
);
"""


def test_submit_and_get_roundtrip(conn):
    job_id = jobs.submit(conn, "sernet", "echo", "hello", {"a": 1}, priority=2)
    job = jobs.get(conn, job_id)
    assert job.id == job_id
    assert job.program == "sernet"
    assert job.task == "echo"
    assert job.input == "hello"
    assert job.params == {"a": 1}
    assert job.priority == 2
    assert job.status == jobs.QUEUED
    assert job.attempts == 0
    assert job.result is None
    assert job.error is None
    assert job.started_at is None


def test_get_unknown_job_returns_none(conn):
    assert jobs.get(conn, 999) is None


@pytest.mark.parametrize(
    "program, task, text",
    [
        ("", "echo", "x"),
        ("  ", "echo", "x"),
        ("sernet", "", "x"),
        ("sernet", "echo", b"bytes"),
    ],
)
def test_submit_validation(conn, program, task, text):
    with pytest.raises(ValueError):
        jobs.submit(conn, program, task, text)


def test_submit_rejects_params_that_are_not_json(conn):
    with pytest.raises(TypeError):
        jobs.submit(conn, "sernet", "echo", "x", {"bad": object()})


def test_claim_next_on_empty_queue_returns_none(conn):
    assert jobs.claim_next(conn) is None


def test_claim_marks_job_running_and_counts_the_attempt(conn):
    job_id = jobs.submit(conn, "sernet", "echo", "x")
    job = jobs.claim_next(conn)
    assert job.id == job_id
    assert job.status == jobs.RUNNING
    assert job.attempts == 1
    assert job.started_at is not None


def test_a_job_is_claimed_only_once(conn):
    jobs.submit(conn, "sernet", "echo", "x")
    assert jobs.claim_next(conn) is not None
    assert jobs.claim_next(conn) is None


def test_priority_orders_jobs_inside_one_program(conn):
    low = jobs.submit(conn, "sernet", "echo", "low", priority=0)
    high = jobs.submit(conn, "sernet", "echo", "high", priority=5)
    assert jobs.claim_next(conn).id == high
    assert jobs.claim_next(conn).id == low


def test_same_priority_is_first_in_first_out(conn):
    first = jobs.submit(conn, "sernet", "echo", "1")
    second = jobs.submit(conn, "sernet", "echo", "2")
    assert jobs.claim_next(conn).id == first
    assert jobs.claim_next(conn).id == second


def test_programs_take_turns(conn):
    a1 = jobs.submit(conn, "sernet", "echo", "a1")
    a2 = jobs.submit(conn, "sernet", "echo", "a2")
    a3 = jobs.submit(conn, "sernet", "echo", "a3")
    b1 = jobs.submit(conn, "opint", "echo", "b1")
    order = [jobs.claim_next(conn).id for _ in range(4)]
    assert order == [a1, b1, a2, a3]


def test_a_new_program_does_not_jump_ahead_forever(conn):
    a1 = jobs.submit(conn, "sernet", "echo", "a1")
    a2 = jobs.submit(conn, "sernet", "echo", "a2")
    assert jobs.claim_next(conn).id == a1
    b1 = jobs.submit(conn, "opint", "echo", "b1")
    b2 = jobs.submit(conn, "opint", "echo", "b2")
    # opint has never been served, so it goes next, then sernet gets its turn
    assert [jobs.claim_next(conn).id for _ in range(3)] == [b1, a2, b2]


def test_finish_stores_the_result(conn):
    job_id = jobs.submit(conn, "sernet", "echo", "x")
    jobs.claim_next(conn)
    jobs.finish(conn, job_id, {"words": 3})
    job = jobs.get(conn, job_id)
    assert job.status == jobs.DONE
    assert job.result == {"words": 3}
    assert job.finished_at is not None


def test_finish_raises_for_a_result_that_is_not_json(conn):
    job_id = jobs.submit(conn, "sernet", "echo", "x")
    jobs.claim_next(conn)
    with pytest.raises(TypeError):
        jobs.finish(conn, job_id, object())
    assert jobs.get(conn, job_id).status == jobs.RUNNING


def test_fail_stores_the_error(conn):
    job_id = jobs.submit(conn, "sernet", "echo", "x")
    jobs.claim_next(conn)
    jobs.fail(conn, job_id, "boom")
    job = jobs.get(conn, job_id)
    assert job.status == jobs.FAILED
    assert job.error == "boom"


def test_finish_and_fail_ignore_jobs_that_are_not_running(conn):
    job_id = jobs.submit(conn, "sernet", "echo", "x")
    jobs.finish(conn, job_id, "nope")
    jobs.fail(conn, job_id, "nope")
    assert jobs.get(conn, job_id).status == jobs.QUEUED


def test_recover_requeues_jobs_left_running(conn):
    job_id = jobs.submit(conn, "sernet", "echo", "x")
    jobs.claim_next(conn)
    assert jobs.recover(conn) == 1
    job = jobs.get(conn, job_id)
    assert job.status == jobs.QUEUED
    assert job.attempts == 1


def test_recover_leaves_finished_jobs_alone(conn):
    job_id = jobs.submit(conn, "sernet", "echo", "x")
    jobs.claim_next(conn)
    jobs.finish(conn, job_id, "ok")
    assert jobs.recover(conn) == 0
    assert jobs.get(conn, job_id).status == jobs.DONE


def test_recover_gives_up_after_max_attempts(conn):
    job_id = jobs.submit(conn, "sernet", "echo", "x")
    for _ in range(jobs.MAX_ATTEMPTS):
        jobs.claim_next(conn)
        jobs.recover(conn)
    job = jobs.get(conn, job_id)
    assert job.status == jobs.FAILED
    assert "gave up" in job.error
    assert job.attempts == jobs.MAX_ATTEMPTS


def test_counts_lists_every_status(conn):
    empty = {"queued": 0, "running": 0, "escalate": 0, "done": 0, "failed": 0}
    assert jobs.counts(conn) == empty
    jobs.submit(conn, "sernet", "echo", "1")
    jobs.submit(conn, "sernet", "echo", "2")
    jobs.claim_next(conn)
    assert jobs.counts(conn) == {**empty, "queued": 1, "running": 1}


def test_reopening_the_database_keeps_the_jobs(db_path):
    first = jobs.connect(db_path)
    job_id = jobs.submit(first, "sernet", "echo", "x")
    first.close()
    second = jobs.connect(db_path)
    assert jobs.get(second, job_id).input == "x"
    second.close()


def test_a_database_from_a_newer_version_is_refused(db_path):
    first = jobs.connect(db_path)
    first.execute("PRAGMA user_version = 99")
    first.close()
    with pytest.raises(RuntimeError):
        jobs.connect(db_path)


def test_default_path_uses_the_environment_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("HEPHAESTUS_DB", str(tmp_path / "custom.db"))
    assert jobs.default_db_path() == tmp_path / "custom.db"


def test_default_path_is_in_the_home_folder(monkeypatch):
    monkeypatch.delenv("HEPHAESTUS_DB", raising=False)
    assert jobs.default_db_path().name == "hephaestus.db"
    assert jobs.default_db_path().parent.name == ".hephaestus"


def test_no_cache_flag_is_stored(conn):
    normal = jobs.submit(conn, "sernet", "echo", "x")
    private = jobs.submit(conn, "sernet", "echo", "x", no_cache=True)
    assert jobs.get(conn, normal).no_cache is False
    assert jobs.get(conn, private).no_cache is True


def test_finish_can_record_a_cache_hit(conn):
    job_id = jobs.submit(conn, "sernet", "echo", "x")
    jobs.claim_next(conn)
    jobs.finish(conn, job_id, "ok", cache_hit=True)
    assert jobs.get(conn, job_id).cache_hit is True


def test_a_normal_finish_is_not_a_cache_hit(conn):
    job_id = jobs.submit(conn, "sernet", "echo", "x")
    jobs.claim_next(conn)
    jobs.finish(conn, job_id, "ok")
    assert jobs.get(conn, job_id).cache_hit is False


def test_a_step_1_database_is_migrated_and_keeps_its_jobs(db_path):
    raw = sqlite3.connect(db_path)
    raw.executescript(V1_JOBS_TABLE)
    raw.execute(
        "INSERT INTO jobs (program, task, input, created_at)"
        " VALUES ('sernet', 'echo', 'old job', 1.0)"
    )
    raw.commit()
    raw.execute("PRAGMA user_version = 1")
    raw.close()

    conn = jobs.connect(db_path)
    old = jobs.get(conn, 1)
    assert old.input == "old job"
    assert old.no_cache is False
    assert old.cache_hit is False
    assert conn.execute("PRAGMA user_version").fetchone()[0] == jobs.SCHEMA_VERSION
    assert cache.stats(conn) == {"entries": 0, "hits": 0}
    new_id = jobs.submit(conn, "opint", "echo", "new job", no_cache=True)
    assert jobs.get(conn, new_id).no_cache is True
    conn.close()

    jobs.connect(db_path).close()  # opening it again must not fail


def test_park_and_claim_escalation(conn):
    first = jobs.submit(conn, "sernet", "echo", "1")
    second = jobs.submit(conn, "sernet", "echo", "2")
    jobs.claim_next(conn)
    jobs.claim_next(conn)
    jobs.park(conn, second, {"first": "answer"})
    jobs.park(conn, first, {"first": "other"})
    assert jobs.counts(conn)["escalate"] == 2
    assert jobs.claim_next(conn) is None  # parked jobs are not in the queue
    got = jobs.claim_escalation(conn)
    assert (got.id, got.status, got.attempts) == (first, jobs.RUNNING, 2)
    assert got.result == {"first": "other"}
    jobs.finish(conn, first, {"final": 1})
    assert jobs.claim_escalation(conn).id == second
    assert jobs.claim_escalation(conn) is None


def test_park_only_applies_to_a_running_job(conn):
    job_id = jobs.submit(conn, "sernet", "echo", "1")
    jobs.park(conn, job_id, {"x": 1})  # still queued: ignored
    assert jobs.get(conn, job_id).status == jobs.QUEUED
