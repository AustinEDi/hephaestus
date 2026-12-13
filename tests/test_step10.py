import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from hephaestus import (
    Client,
    chat,
    embed,
    engine,
    entities,
    jobs,
    semcache,
    worker,
)
from hephaestus.embed import EmbedError, FakeEmbedder, ServerEmbedder
from hephaestus.engine import FakeEngine

DOC = """TAX INVOICE
Acme Supplies (Pty) Ltd
VAT No: 4123456789
Invoice No: INV-20431
Date: 03/11/2026
Bill to: Beta Traders
Copy paper A4 (box) 5 x R120,00
Toner cartridge 2 x R1 450,00
Total: R4 310,55
Thank you for your business and prompt payment of this invoice.
"""
FIELDS = {"fields": [
    {"name": "invoice_no", "kind": "invoice_no", "required": True},
    {"name": "supplier_name", "required": True},
    {"name": "total", "kind": "amount", "required": True},
]}
ANSWER = json.dumps({"invoice_no": "INV-20431",
                     "supplier_name": "Acme Supplies (Pty) Ltd",
                     "total": "R4 310,55"})


@pytest.fixture(autouse=True)
def reset():
    yield
    engine.set_engine(None)
    embed.set_embedder(None)


class Counting(FakeEngine):
    def identity(self):
        return "small"


def run(db_path, text, task="extract", params=FIELDS, **kw):
    with Client("sernet", db_path) as c:
        i = c.submit(task, text, params, **kw)
        worker.run(db_path, stop_when_idle=True)
        return c.get(i)


# --- embedder


class Handler(BaseHTTPRequestHandler):
    reply = None
    status = 200

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._send({"data": [{"id": "bge-small"}]})

    def do_POST(self):
        n = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(n))
        data = [{"index": i, "embedding": [3.0, 4.0]}
                for i, _ in enumerate(body["input"])][::-1]
        self._send(Handler.reply or {"data": data})

    def _send(self, payload):
        raw = json.dumps(payload).encode()
        self.send_response(Handler.status)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture
def embed_server():
    Handler.reply, Handler.status = None, 200
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_server_embedder(embed_server):
    e = ServerEmbedder(embed_server)
    vecs = e.embed(["a", "b"])
    assert vecs == [[0.6, 0.8], [0.6, 0.8]]  # sorted by index, made unit length
    assert e.identity() == "bge-small"


def test_server_embedder_errors(embed_server):
    Handler.reply = {"data": []}
    with pytest.raises(EmbedError):
        ServerEmbedder(embed_server).embed(["a"])
    Handler.reply, Handler.status = None, 500
    with pytest.raises(EmbedError, match="HTTP 500"):
        ServerEmbedder(embed_server).embed(["a"])
    with pytest.raises(EmbedError, match="cannot reach"):
        ServerEmbedder("http://127.0.0.1:1").embed(["a"])
    assert ServerEmbedder("http://127.0.0.1:1").identity() == ""


def test_vectors_pack_and_compare():
    v = [0.6, 0.8]
    assert embed.unpack(embed.pack(v)) == pytest.approx(v)
    assert embed.cosine(v, v) == pytest.approx(1.0)
    f = FakeEmbedder()
    a, b, c = f.embed(["Acme Supplies", "Acme Supplies Ltd", "zzz qqq xxx"])
    assert embed.cosine(a, b) > embed.cosine(a, c)


def test_embedder_comes_from_the_environment(monkeypatch):
    assert embed.get_embedder() is None
    monkeypatch.setenv("HEPHAESTUS_EMBED_URL", "http://127.0.0.1:8082/")
    assert embed.get_embedder().url == "http://127.0.0.1:8082"


# --- semantic cache through the worker


def setup_models():
    fake = Counting([ANSWER])
    engine.set_engine(fake)
    embed.set_embedder(FakeEmbedder())
    return fake


def test_a_rescanned_copy_is_reused_without_the_model(db_path):
    fake = setup_models()
    first = run(db_path, DOC)
    rescanned = "  ".join(DOC.split("\n"))  # different text, same content
    second = run(db_path, rescanned)
    assert first.cache_hit is False and second.cache_hit is True
    assert len(fake.calls) == 1
    assert second.result["reused"]["similarity"] >= 0.97
    f = second.result["fields"]["total"]
    assert rescanned[f["start"]:f["end"]] == f["text"] == "R4 310,55"


def test_a_different_number_is_never_reused(db_path):
    fake = setup_models()
    run(db_path, DOC)
    other = DOC.replace("R4 310,55", "R4 310,56")
    run(db_path, other)
    assert len(fake.calls) == 2


def test_reuse_is_refused_if_a_value_is_not_in_the_new_document(db_path):
    fake = setup_models()
    run(db_path, DOC)
    typo = DOC.replace("Acme Supplies", "Acme Suppliez")
    job = run(db_path, typo)
    assert len(fake.calls) == 2 and "reused" not in job.result
    assert job.result["fields"]["supplier_name"]["ok"] is False


def test_without_an_embedder_nothing_is_reused(db_path):
    fake = Counting([ANSWER])
    engine.set_engine(fake)
    run(db_path, DOC)
    run(db_path, "  ".join(DOC.split("\n")))
    assert len(fake.calls) == 2


def test_no_cache_jobs_skip_the_semantic_cache(db_path):
    fake = setup_models()
    run(db_path, DOC, no_cache=True)
    run(db_path, "  ".join(DOC.split("\n")), no_cache=True)
    assert len(fake.calls) == 2
    conn = jobs.connect(db_path)
    assert semcache.stats(conn)["entries"] == 0
    conn.close()


def test_failed_checks_are_never_stored(db_path):
    fake = Counting([json.dumps({"invoice_no": None, "supplier_name": None,
                                 "total": None})])
    engine.set_engine(fake)
    embed.set_embedder(FakeEmbedder())
    run(db_path, DOC)
    conn = jobs.connect(db_path)
    assert semcache.stats(conn)["entries"] == 0
    conn.close()


def test_different_params_or_models_do_not_share(db_path):
    fake = setup_models()
    run(db_path, DOC)
    run(db_path, "  ".join(DOC.split("\n")),
        params={"fields": FIELDS["fields"][:2]})
    assert len(fake.calls) == 2


def test_expired_entries_are_not_reused(db_path):
    conn = jobs.connect(db_path)
    emb = FakeEmbedder()
    p = semcache.probe(emb, "extract", 1, {}, "m", DOC)
    semcache.store(conn, p, "extract", {"fields": {}}, ttl_seconds=10, now=1000)
    ident = lambda r, t: dict(r)  # noqa: E731
    assert semcache.lookup(conn, p, ident, DOC, now=1005) is not None
    assert semcache.lookup(conn, p, ident, DOC, now=1011) is None
    assert semcache.purge_expired(conn, now=1011) == 1
    conn.close()


def test_a_length_mismatch_is_not_reused(db_path):
    conn = jobs.connect(db_path)
    emb = FakeEmbedder()
    p = semcache.probe(emb, "extract", 1, {}, "m", DOC)
    semcache.store(conn, p, "extract", {"fields": {}}, 100)
    longer = semcache.Probe(p.scope, p.numsig, p.chars * 2, p.vec)
    assert semcache.lookup(conn, longer, lambda r, t: dict(r), DOC) is None
    conn.close()


# --- entities


@pytest.fixture
def reg(conn):
    emb = FakeEmbedder()
    for name in ("Acme Supplies (Pty) Ltd", "Beta Traders CC", "Karoo Mining"):
        entities.register(conn, "company", name, emb)
    return conn, emb


def test_same_name_after_normalizing_is_a_match(reg):
    conn, emb = reg
    out = entities.match(conn, "company", "ACME SUPPLIES PTY LTD", emb)
    assert out["decision"] == "match"
    assert out["candidates"][0]["score"] == 1.0
    assert out["candidates"][0]["name"] == "Acme Supplies (Pty) Ltd"


def test_a_new_name_is_new(reg):
    conn, emb = reg
    out = entities.match(conn, "company", "Zulu Logistics", emb)
    assert out["decision"] == "new" and out["candidates"] == []


def test_a_partly_shared_name_is_not_a_confident_match(reg):
    conn, emb = reg
    out = entities.match(conn, "company", "Acme Supplies South Africa", emb)
    assert out["decision"] in ("possible", "new")
    assert out["decision"] != "match"


def test_works_without_an_embedder(reg):
    conn, _ = reg
    out = entities.match(conn, "company", "beta traders")
    assert out["decision"] == "match"


def test_register_is_idempotent_and_kinds_are_separate(conn):
    a = entities.register(conn, "company", "Acme (Pty) Ltd")
    assert entities.register(conn, "company", "ACME") == a
    assert entities.match(conn, "person", "Acme")["decision"] == "new"
    with pytest.raises(ValueError):
        entities.match(conn, "Bad Kind", "x")
    with pytest.raises(ValueError):
        entities.match(conn, "company", "  ")


def test_entity_match_task_registers_only_new_names(db_path):
    embed.set_embedder(FakeEmbedder())
    first = run(db_path, "Karoo Mining", "entity_match",
                {"register": True})
    again = run(db_path, "KAROO MINING (PTY) LTD", "entity_match",
                {"register": True})
    assert first.result["decision"] == "new" and first.result["registered_id"]
    assert again.result["decision"] == "match"
    assert again.result["registered_id"] is None
    assert again.cache_hit is False


# --- chat


def seed(conn):
    def add(program, task, text, status, result=None, error=None, age=60):
        i = jobs.submit(conn, program, task, text)
        jobs.claim_next(conn)
        if status == jobs.DONE:
            jobs.finish(conn, i, result)
        elif status == jobs.FAILED:
            jobs.fail(conn, i, error)
        conn.execute("UPDATE jobs SET started_at = ?, finished_at = ? WHERE id = ?",
                     (time.time() - age, time.time() - age + 12, i))
        return i

    ok = {"complete": True, "missing": [], "fields": {},
          "route": {"tier": "A", "escalated": False, "ok": True}}
    review = {"complete": False, "missing": ["total"],
              "fields": {"total": {"reason": "value is not in the document"}},
              "route": {"tier": "B", "escalated": True, "ok": False}}
    add("sernet", "extract", "secret invoice text", jobs.DONE, ok)
    add("sernet", "extract", "another one", jobs.DONE, review)
    add("opint", "classify", "x", jobs.FAILED,
        error="EngineError: cannot reach the model server at http://x; is "
              "llama-server running?")
    jobs.submit(conn, "opint", "summarize", "waiting")
    return conn


def say(conn, line, runner=None, db=None):
    return chat.run_command(conn, db, line, runner)


def test_chat_basic_commands(conn):
    seed(conn)
    assert "queued 1" in say(conn, "queue")
    failed = say(conn, "failed today")
    assert "#3" in failed and "cannot reach" in failed
    listing = say(conn, "jobs sernet")
    assert "#1" in listing and "#2" in listing and "NEEDS REVIEW" in listing
    assert "No jobs for nobody" in say(conn, "jobs nobody")
    detail = say(conn, "job #2")
    assert "input 11 characters" in detail
    assert "secret" not in say(conn, "job 1")  # client text is never printed
    assert "result:" in say(conn, "job 1 full")
    assert say(conn, "entities") == "The entity registry is empty."


def test_chat_why(conn):
    seed(conn)
    why2 = say(conn, "why 2")
    assert "bigger model answered" in why2
    assert "required field 'total' was not found" in why2
    assert "rejected: value is not in the document" in why2
    why3 = say(conn, "why #3")
    assert "model server is not running" in why3
    assert "waiting its turn" in say(conn, "why 4")
    assert "checks passed" in say(conn, "why 1")


def test_chat_stats(conn):
    seed(conn)
    out = say(conn, "stats")
    assert "escalated to the big model 1" in out
    assert "needing review 1" in out
    assert "extract: 2 run" in out
    assert "failed 1x: EngineError" in out


def test_chat_errors_are_messages_not_crashes(conn):
    seed(conn)
    assert "there is no job #99" in say(conn, "job 99")
    assert "give a job number" in say(conn, "why banana")
    assert "usage: jobs" in say(conn, "jobs")
    assert "I don't know 'dance'" in say(conn, "dance now")
    assert "help" in say(conn, "help").lower() or "queue" in say(conn, "help")
    assert say(conn, "quit") is None
    assert say(conn, "") == ""


def test_chat_is_read_only(db_path):
    conn = chat._open_readonly(db_path)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("INSERT INTO entities (kind, name, key, created_at)"
                     " VALUES ('c', 'n', 'k', 1)")
    conn.close()


def test_context_has_metadata_not_client_text(conn):
    seed(conn)
    context = chat.build_context(conn)
    assert "secret invoice text" not in context
    assert context.startswith("[job 1]") and "[job 3]" in context
    assert "checks failed" in context


def test_citations_point_at_the_right_jobs(conn):
    seed(conn)
    context = chat.build_context(conn)
    start = context.index("[job 3]")
    assert chat.cite(context, start, start + 20) == [3]
    assert chat.cite(context, 0, len(context)) == [1, 2, 3, 4]


def test_ask_cites_job_numbers(db_path):
    conn = seed(jobs.connect(db_path))
    conn.execute("UPDATE jobs SET status = 'done' WHERE status = 'queued'")
    context = chat.build_context(conn)
    quote = context.split("\n")[2].split("; error")[0]
    engine.set_engine(Counting([json.dumps(
        {"answer": "Job 3 failed because the model server was down.",
         "quote": quote}), "unused"]))
    out = say(conn, "ask: why did the opint job fail?",
              runner=lambda: worker.run(db_path, stop_when_idle=True), db=db_path)
    assert "Job 3 failed" in out and "#3" in out
    engine.set_engine(Counting([json.dumps(
        {"answer": "Everything is fine.", "quote": "made up quote"})]))
    out = say(conn, "ask: how is it going?",
              runner=lambda: worker.run(db_path, stop_when_idle=True), db=db_path)
    assert out.startswith("I could not back this up")
    conn.close()
