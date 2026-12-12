import logging

from hephaestus import Client, jobs, tasks, worker


@tasks.register("boom")
def _boom(text, params):
    raise RuntimeError("kaboom")


@tasks.register("not_json")
def _not_json(text, params):
    return object()


def test_run_one_on_an_empty_queue_returns_false(conn):
    assert worker.run_one(conn) is False


def test_echo_job_is_done(conn):
    job_id = jobs.submit(conn, "sernet", "echo", "hello")
    assert worker.run_one(conn) is True
    job = jobs.get(conn, job_id)
    assert job.status == jobs.DONE
    assert job.result == "hello"


def test_count_words_job(conn):
    job_id = jobs.submit(conn, "sernet", "count_words", "one two three")
    worker.run_one(conn)
    assert jobs.get(conn, job_id).result == {"words": 3, "chars": 13}


def test_unknown_task_fails_with_a_clear_error(conn):
    job_id = jobs.submit(conn, "sernet", "nope", "x")
    worker.run_one(conn)
    job = jobs.get(conn, job_id)
    assert job.status == jobs.FAILED
    assert job.error == "unknown task: nope"


def test_a_task_that_raises_fails_the_job_and_the_worker_carries_on(conn):
    bad = jobs.submit(conn, "sernet", "boom", "x")
    good = jobs.submit(conn, "sernet", "echo", "fine")
    worker.run_one(conn)
    worker.run_one(conn)
    assert jobs.get(conn, bad).status == jobs.FAILED
    assert jobs.get(conn, bad).error.startswith("RuntimeError: kaboom")
    assert jobs.get(conn, good).status == jobs.DONE


def test_a_result_that_is_not_json_fails_the_job(conn):
    job_id = jobs.submit(conn, "sernet", "not_json", "x")
    worker.run_one(conn)
    job = jobs.get(conn, job_id)
    assert job.status == jobs.FAILED
    assert "JSON" in job.error


def test_run_processes_everything_then_stops_when_idle(db_path):
    with Client("sernet", db_path) as a, Client("opint", db_path) as b:
        for i in range(2):
            a.submit("echo", f"a{i}")
        b.submit("echo", "b0")
    assert worker.run(db_path, stop_when_idle=True) == 3
    conn = jobs.connect(db_path)
    assert jobs.counts(conn)["done"] == 3
    conn.close()


def test_a_restart_picks_up_a_job_left_running(db_path):
    conn = jobs.connect(db_path)
    job_id = jobs.submit(conn, "sernet", "echo", "x")
    jobs.claim_next(conn)  # the "crash": claimed but never finished
    conn.close()
    worker.run(db_path, stop_when_idle=True)
    conn = jobs.connect(db_path)
    job = jobs.get(conn, job_id)
    conn.close()
    assert job.status == jobs.DONE
    assert job.attempts == 2


def test_logs_never_contain_the_input_text(db_path, caplog):
    with Client("sernet", db_path) as client:
        client.submit("echo", "secret-client-text")
    with caplog.at_level(logging.INFO, logger="hephaestus.worker"):
        worker.run(db_path, stop_when_idle=True)
    assert "job 1" in caplog.text
    assert "secret-client-text" not in caplog.text


def test_main_with_once_processes_the_queue_and_exits(db_path):
    with Client("sernet", db_path) as client:
        job_id = client.submit("echo", "hi")
    assert worker.main(["--db", str(db_path), "--once"]) == 0
    conn = jobs.connect(db_path)
    assert jobs.get(conn, job_id).status == jobs.DONE
    conn.close()
