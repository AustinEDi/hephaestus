import json

import pytest

from hephaestus import Client, engine, extract, jobs, reader, worker
from hephaestus.engine import EngineError, FakeEngine

DOC = "Invoice No: INV-20431\nTotal: R4 310,55\nAcme Supplies (Pty) Ltd\n"
FIELDS = {"fields": [{"name": "total", "kind": "amount", "required": True}]}
GOOD = json.dumps({"total": "R4 310,55"})
INVENTED = json.dumps({"total": "R999,00"})  # not in the document: rejected


@pytest.fixture(autouse=True)
def reset_engine():
    yield
    engine.set_engine(None)


class Named(FakeEngine):
    def __init__(self, script, name, log=None):
        super().__init__(script)
        self.name_ = name
        self.log = log if log is not None else []

    def identity(self):
        return self.name_

    def complete(self, prompt, **kw):
        self.log.append(self.name_)
        return super().complete(prompt, **kw)


class Down(Named):
    def complete(self, prompt, **kw):
        raise EngineError("server is down")


def setup(a, b=None):
    engine.set_engine(a, "A")
    if b is not None:
        engine.set_engine(b, "B")


def run_jobs(db_path, *texts, task="extract", params=FIELDS):
    with Client("sernet", db_path) as c:
        ids = [c.submit(task, t, params) for t in texts]
        worker.run(db_path, stop_when_idle=True)
        return [c.get(i) for i in ids]


def test_a_good_first_answer_is_final(db_path):
    a, b = Named([GOOD], "small"), Named([GOOD], "big")
    setup(a, b)
    (job,) = run_jobs(db_path, DOC)
    assert job.status == jobs.DONE and job.result["fields"]["total"]["ok"]
    assert job.result["route"] == {"tier": "A", "escalated": False, "ok": True}
    assert b.calls == []


def test_a_failed_check_is_retried_on_the_big_model(db_path):
    a, b = Named([INVENTED], "small"), Named([GOOD], "big")
    setup(a, b)
    (job,) = run_jobs(db_path, DOC)
    assert job.status == jobs.DONE
    assert job.result["fields"]["total"]["value"] == "4310.55"
    assert job.result["route"] == {"tier": "B", "escalated": True, "ok": True}
    assert len(a.calls) == 1 and len(b.calls) == 1


def test_escalations_wait_until_the_queue_is_empty(db_path):
    order = []
    a = Named([INVENTED, GOOD, GOOD], "small", order)
    b = Named([GOOD], "big", order)
    setup(a, b)
    first, second, third = run_jobs(db_path, DOC, DOC + " ", DOC + "  ")
    assert order == ["small", "small", "small", "big"]
    assert first.result["route"]["tier"] == "B"
    assert second.result["route"]["tier"] == third.result["route"]["tier"] == "A"


def test_when_the_big_model_fails_too_the_answer_is_flagged(db_path):
    setup(Named([INVENTED], "small"), Named([INVENTED], "big"))
    (job,) = run_jobs(db_path, DOC)
    assert job.status == jobs.DONE
    assert job.result["route"] == {"tier": "B", "escalated": True, "ok": False}
    assert job.result["fields"]["total"]["ok"] is False


def test_an_unreachable_big_model_keeps_the_first_answer(db_path):
    setup(Named([INVENTED], "small"), Down([GOOD], "big"))
    (job,) = run_jobs(db_path, DOC)
    assert job.status == jobs.DONE
    route = job.result["route"]
    assert (route["tier"], route["escalated"], route["ok"]) == ("A", False, False)
    assert "escalation failed" in route["note"]


def test_without_a_big_model_nothing_is_parked(db_path):
    setup(Named([INVENTED], "small"))
    (job,) = run_jobs(db_path, DOC)
    assert job.status == jobs.DONE
    assert job.result["route"] == {"tier": "A", "escalated": False, "ok": False}


def test_final_results_are_cached_under_both_models(db_path):
    a, b = Named([INVENTED], "small"), Named([GOOD], "big")
    setup(a, b)
    (first,) = run_jobs(db_path, DOC)
    (second,) = run_jobs(db_path, DOC)
    assert first.result["route"]["tier"] == "B"
    assert second.cache_hit is True and second.result == first.result
    assert len(a.calls) == 1  # the repeat never reached any model
    # a different pair of models must not reuse it
    setup(Named([INVENTED], "small"), Named([GOOD], "bigger"))
    (third,) = run_jobs(db_path, DOC)
    assert third.cache_hit is False


def test_classify_escalates_when_the_small_model_is_unsure(db_path):
    unsure = json.dumps({"label": "unknown", "quote": None})
    sure = json.dumps({"label": "invoice", "quote": "Invoice No: INV-20431"})
    setup(Named([unsure], "small"), Named([sure], "big"))
    (job,) = run_jobs(db_path, DOC, task="classify",
                      params={"labels": ["invoice", "contract"]})
    assert job.result["label"] == "invoice"
    assert job.result["route"]["escalated"] is True


def test_tasks_without_a_check_never_escalate(db_path):
    a, b = Named(["- x"], "small"), Named(["- y"], "big")
    setup(a, b)
    (job,) = run_jobs(db_path, "line one\nline two", task="prompt", params={})
    assert job.status == jobs.DONE and b.calls == []
    assert "route" not in job.result


def test_wait_does_not_return_a_parked_job(db_path):
    with Client("sernet", db_path) as c:
        job_id = c.submit("extract", DOC, FIELDS)
        jobs.claim_next(c._conn)
        jobs.park(c._conn, job_id, {"first": "answer"})
        with pytest.raises(TimeoutError):
            c.wait(job_id, timeout=0.3, poll=0.1)


def test_check_functions():
    ok = {"complete": True, "fields": {"a": {"reason": None},
                                       "b": {"reason": "not found"}}}
    assert extract.result_ok(ok) is True
    assert extract.result_ok({**ok, "complete": False}) is False
    bad = {"complete": True, "fields": {"a": {"reason": "not a valid date"}}}
    assert extract.result_ok(bad) is False
    assert reader.classify_ok({"confident": True}) is True
    assert reader.classify_ok({"confident": False}) is False
    assert reader.summarize_ok({"unsupported_numbers": [], "cut_off": False})
    assert not reader.summarize_ok({"unsupported_numbers": ["9"], "cut_off": False})
    assert not reader.summarize_ok({"unsupported_numbers": [], "cut_off": True})
    assert reader.ask_ok({"supported": True})
    assert not reader.ask_ok({"supported": False})


# --- engine tiers


def test_tier_b_comes_from_the_environment(monkeypatch):
    assert engine.has_tier_b() is False
    monkeypatch.setenv("HEPHAESTUS_MODEL_B", "qwen-2b")
    monkeypatch.setenv("HEPHAESTUS_MODEL_A", "qwen-0.8b")
    assert engine.has_tier_b() is True
    assert engine.get_engine().model == "qwen-0.8b"
    with engine.use_tier("B"):
        assert engine.get_engine().model == "qwen-2b"
    assert engine.get_engine().model == "qwen-0.8b"
    assert engine.routing_identity() == "qwen-0.8b>qwen-2b"


def test_tier_b_can_be_another_server(monkeypatch):
    monkeypatch.setenv("HEPHAESTUS_LLM_URL_B", "http://192.168.1.50:8080/")
    with engine.use_tier("B"):
        assert engine.get_engine().url == "http://192.168.1.50:8080"


def test_use_tier_rejects_unknown_tiers():
    with pytest.raises(ValueError):
        with engine.use_tier("C"):
            pass


def test_asking_for_tier_b_when_it_is_off_is_an_error():
    with pytest.raises(EngineError):
        with engine.use_tier("B"):
            engine.get_engine()


def test_routing_identity_with_fakes_and_unknown_models():
    engine.set_engine(Named(["x"], "small"))
    assert engine.routing_identity() == "small"
    engine.set_engine(Named(["x"], "big"), "B")
    assert engine.routing_identity() == "small>big"
    engine.set_engine(Named(["x"], ""), "B")
    assert engine.routing_identity() == ""
