"""The built-in no-model tasks, run through the real queue and worker."""

import json

from hephaestus import Client, cache, jobs, worker

ID = "8001015009087"


def run(db_path, task, text, params=None):
    with Client("sernet", db_path) as client:
        job_id = client.submit(task, text, params)
        worker.run(db_path, stop_when_idle=True)
        return client.get(job_id)


def test_normalize_task_amount(db_path):
    job = run(db_path, "normalize", "R4 310,55", {"kind": "amount"})
    assert job.status == jobs.DONE
    assert job.result == {"kind": "amount", "value": "4310.55", "ok": True}


def test_normalize_task_date_with_day_first_off(db_path):
    job = run(db_path, "normalize", "03/11/2026", {"kind": "date", "day_first": False})
    assert job.result["value"] == "2026-03-11"


def test_normalize_task_reports_an_unreadable_value(db_path):
    job = run(db_path, "normalize", "banana", {"kind": "amount"})
    assert job.status == jobs.DONE
    assert job.result == {"kind": "amount", "value": None, "ok": False}


def test_normalize_task_needs_a_known_kind(db_path):
    missing = run(db_path, "normalize", "R5", {})
    assert missing.status == jobs.FAILED
    assert "params.kind is required" in missing.error
    unknown = run(db_path, "normalize", "R5", {"kind": "colour"})
    assert unknown.status == jobs.FAILED


def test_redact_task_masks_and_counts(db_path):
    job = run(db_path, "redact", f"ID {ID}, mail jo@x.co")
    assert job.status == jobs.DONE
    assert job.result == {
        "text": "ID [ID_1], mail [EMAIL_1]",
        "counts": {"id": 1, "email": 1},
    }


def test_redact_task_result_never_contains_the_originals(db_path):
    job = run(db_path, "redact", f"ID {ID}, mail jo@x.co, tel 060 849 2258")
    stored = json.dumps(job.result)
    for original in (ID, "jo@x.co", "060 849 2258"):
        assert original not in stored


def test_redact_task_can_limit_kinds(db_path):
    job = run(db_path, "redact", "jo@x.co 060 849 2258", {"kinds": ["email"]})
    assert job.result["text"] == "[EMAIL_1] 060 849 2258"


def test_redact_task_rejects_unknown_kinds(db_path):
    job = run(db_path, "redact", "x", {"kinds": ["shoe_size"]})
    assert job.status == jobs.FAILED


def test_these_tasks_are_never_cached(db_path):
    with Client("sernet", db_path) as client:
        client.submit("redact", "jo@x.co")
        client.submit("redact", "jo@x.co")
        client.submit("normalize", "R5", {"kind": "amount"})
        client.submit("normalize", "R5", {"kind": "amount"})
    worker.run(db_path, stop_when_idle=True)
    conn = jobs.connect(db_path)
    assert cache.stats(conn)["entries"] == 0
    assert [jobs.get(conn, i).cache_hit for i in range(1, 5)] == [False] * 4
    conn.close()


def test_chunk_task(db_path):
    text = "Para one.\n\n" + "word " * 60
    result = run(db_path, "chunk", text, {"max_chars": 100}).result
    assert result["count"] == len(result["chunks"]) >= 2
    assert result["chunks"][0]["approx_tokens"] >= 1


def test_chunk_task_bad_params_fail(db_path):
    job = run(db_path, "chunk", "text " * 50, {"max_chars": 5})
    assert job.status == jobs.FAILED


def test_find_task(db_path):
    job = run(db_path, "find", "Total R10.00 on 2026-11-03", {"kinds": ["amount"]})
    assert job.result["counts"] == {"amount": 1}
    assert job.result["matches"][0]["value"] == "10.00"


def test_chunk_and_find_are_never_cached(db_path):
    run(db_path, "chunk", "hello " * 30)
    run(db_path, "find", "R10.00")
    assert cache.stats(jobs.connect(db_path))["entries"] == 0
