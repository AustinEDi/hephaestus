from hephaestus import Client, jobs, worker

DAY = 86400


def make_job(conn, status=jobs.DONE, age_days=100, text="secret text"):
    job_id = jobs.submit(conn, "sernet", "echo", text, {"k": 1})
    if status in (jobs.DONE, jobs.FAILED):
        jobs.claim_next(conn)
        if status == jobs.DONE:
            jobs.finish(conn, job_id, {"out": text})
        else:
            jobs.fail(conn, job_id, "boom")
        conn.execute(
            "UPDATE jobs SET finished_at = finished_at - ? WHERE id = ?",
            (age_days * DAY, job_id),
        )
    return job_id


def test_old_finished_jobs_lose_text_but_keep_the_record(conn):
    done = make_job(conn)
    failed = make_job(conn, jobs.FAILED)
    assert jobs.scrub_old(conn, 90) == 2
    for job_id in (done, failed):
        job = jobs.get(conn, job_id)
        assert job.input == "" and job.result is None
        assert job.scrubbed is True
        assert (job.program, job.task, job.params) == ("sernet", "echo", {"k": 1})
    assert jobs.get(conn, done).status == jobs.DONE
    assert jobs.get(conn, failed).error == "boom"


def test_recent_and_unfinished_jobs_are_untouched(conn):
    recent = make_job(conn, age_days=10)
    queued = make_job(conn, jobs.QUEUED)
    assert jobs.scrub_old(conn, 90) == 0
    assert jobs.get(conn, recent).input == "secret text"
    assert jobs.get(conn, recent).scrubbed is False
    assert jobs.get(conn, queued).input == "secret text"


def test_scrubbing_is_not_repeated(conn):
    make_job(conn)
    assert jobs.scrub_old(conn, 90) == 1
    assert jobs.scrub_old(conn, 90) == 0


def test_zero_days_keeps_everything(conn):
    job_id = make_job(conn, age_days=1000)
    assert jobs.scrub_old(conn, 0) == 0
    assert jobs.get(conn, job_id).input == "secret text"


def test_worker_scrubs_at_start(db_path):
    conn = jobs.connect(db_path)
    job_id = make_job(conn)
    conn.close()
    worker.run(db_path, stop_when_idle=True)
    with Client("sernet", db_path) as client:
        assert client.get(job_id).input == ""
    worker.run(db_path, stop_when_idle=True, retention_days=0)  # no error


def test_worker_retention_zero_keeps_text(db_path):
    conn = jobs.connect(db_path)
    job_id = make_job(conn)
    conn.close()
    worker.run(db_path, stop_when_idle=True, retention_days=0)
    conn = jobs.connect(db_path)
    assert jobs.get(conn, job_id).input == "secret text"
    conn.close()


def test_scrubbed_text_is_gone_from_the_file(db_path):
    conn = jobs.connect(db_path)
    make_job(conn, text="UNIQUE-MARKER-12345")
    jobs.scrub_old(conn, 90)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    assert b"UNIQUE-MARKER-12345" not in db_path.read_bytes()


def test_a_step_2_database_gains_the_column(db_path):
    conn = jobs.connect(db_path)
    conn.execute("ALTER TABLE jobs DROP COLUMN scrubbed_at")
    conn.execute("PRAGMA user_version = 2")
    conn.close()
    conn = jobs.connect(db_path)
    assert jobs.scrub_old(conn, 90) == 0
    assert conn.execute("PRAGMA user_version").fetchone()[0] == jobs.SCHEMA_VERSION
    conn.close()
