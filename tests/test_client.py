import pytest

from hephaestus import Client, jobs, worker


def test_submit_returns_an_id_and_the_job_is_queued(db_path):
    with Client("sernet", db_path) as client:
        job_id = client.submit("echo", "hi")
        job = client.get(job_id)
    assert job.status == jobs.QUEUED
    assert job.program == "sernet"


def test_programs_share_one_queue(db_path):
    with Client("sernet", db_path) as a, Client("opint", db_path) as b:
        a.submit("echo", "from a")
        b.submit("echo", "from b")
        conn = jobs.connect(db_path)
        assert jobs.counts(conn)["queued"] == 2
        conn.close()


def test_get_unknown_job_returns_none(db_path):
    with Client("sernet", db_path) as client:
        assert client.get(12345) is None


def test_wait_returns_the_finished_job(db_path):
    with Client("opint", db_path) as client:
        job_id = client.submit("echo", "hi")
        worker.run(db_path, stop_when_idle=True)
        job = client.wait(job_id, timeout=5, poll=0.01)
    assert job.status == jobs.DONE
    assert job.result == "hi"


def test_wait_returns_failed_jobs_too(db_path):
    with Client("opint", db_path) as client:
        job_id = client.submit("no_such_task", "hi")
        worker.run(db_path, stop_when_idle=True)
        job = client.wait(job_id, timeout=5, poll=0.01)
    assert job.status == jobs.FAILED


def test_wait_times_out_when_nothing_runs_the_job(db_path):
    with Client("opint", db_path) as client:
        job_id = client.submit("echo", "hi")
        with pytest.raises(TimeoutError):
            client.wait(job_id, timeout=0.05, poll=0.01)


def test_wait_for_an_unknown_job_raises_key_error(db_path):
    with Client("opint", db_path) as client:
        with pytest.raises(KeyError):
            client.wait(404, timeout=1, poll=0.01)


@pytest.mark.parametrize("name", ["", "   "])
def test_a_client_needs_a_program_name(db_path, name):
    with pytest.raises(ValueError):
        Client(name, db_path)


def test_the_client_uses_the_environment_database(monkeypatch, tmp_path):
    target = tmp_path / "env.db"
    monkeypatch.setenv("HEPHAESTUS_DB", str(target))
    with Client("sernet") as client:
        client.submit("echo", "hi")
    assert target.exists()


def test_submit_can_ask_for_no_cache(db_path):
    with Client("sernet", db_path) as client:
        job_id = client.submit("echo", "hi", no_cache=True)
        assert client.get(job_id).no_cache is True


def test_a_repeated_job_is_served_from_the_cache(db_path):
    with Client("sernet", db_path) as client:
        first = client.submit("count_words", "one two")
        second = client.submit("count_words", "one two")
        worker.run(db_path, stop_when_idle=True)
        assert client.get(first).cache_hit is False
        assert client.get(second).cache_hit is True
        assert client.get(second).result == {"words": 2, "chars": 7}
