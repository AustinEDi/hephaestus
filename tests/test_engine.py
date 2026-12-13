import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from hephaestus import Client, engine, jobs, worker
from hephaestus.engine import (
    EngineError,
    FakeEngine,
    ServerEngine,
    clean_answer,
)


class Handler(BaseHTTPRequestHandler):
    seen = []
    reply = {
        "choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 2},
    }
    status = 200
    raw = None

    def log_message(self, *args):
        pass

    def _send(self, code, payload):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(self.status, {"status": "ok"})

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        Handler.seen.append((self.path, json.loads(self.rfile.read(length))))
        payload = Handler.reply if Handler.raw is None else Handler.raw
        self._send(self.status, payload)


@pytest.fixture
def server():
    Handler.seen = []
    Handler.status = 200
    Handler.raw = None
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def reset_engine():
    yield
    engine.set_engine(None)


def test_clean_answer_removes_thinking():
    assert clean_answer("<think>hmm</think>\n\nAnswer") == "Answer"
    assert clean_answer("Answer <think>never finished") == "Answer"
    assert clean_answer("  plain  ") == "plain"


def test_server_engine_completes(server):
    done = ServerEngine(server).complete("ping", system="Be brief", max_tokens=20)
    assert (done.text, done.tokens_in, done.tokens_out) == ("pong", 7, 2)
    assert done.finished is True
    path, body = Handler.seen[0]
    assert path == "/v1/chat/completions"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["max_tokens"] == 20 and body["temperature"] == 0.0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "response_format" not in body


def test_json_schema_is_sent(server):
    schema = {"type": "object"}
    ServerEngine(server).complete("x", json_schema=schema)
    body = Handler.seen[0][1]
    assert body["response_format"]["json_schema"]["schema"] == schema


def test_cut_off_answer_is_flagged(server):
    Handler.raw = {
        "choices": [{"message": {"content": "abc"}, "finish_reason": "length"}]
    }
    done = ServerEngine(server).complete("x")
    assert done.finished is False and done.tokens_in == 0


def test_health(server):
    assert ServerEngine(server).healthy() is True
    assert ServerEngine("http://127.0.0.1:1").healthy() is False


def test_unreachable_server_gives_a_clear_error():
    with pytest.raises(EngineError, match="llama-server running"):
        ServerEngine("http://127.0.0.1:1").complete("x")


def test_http_error_and_bad_replies(server):
    Handler.status = 500
    with pytest.raises(EngineError, match="HTTP 500"):
        ServerEngine(server).complete("x")
    Handler.status = 200
    Handler.raw = b"not json"
    with pytest.raises(EngineError, match="not JSON"):
        ServerEngine(server).complete("x")
    Handler.raw = {"choices": []}
    with pytest.raises(EngineError, match="no answer"):
        ServerEngine(server).complete("x")


def test_max_tokens_validated(server):
    with pytest.raises(ValueError):
        ServerEngine(server).complete("x", max_tokens=0)


def test_fake_engine_script_and_record():
    fake = FakeEngine(["one", "two"])
    assert [fake.complete("a").text, fake.complete("b").text,
            fake.complete("c").text] == ["one", "two", "two"]
    assert fake.calls[1]["prompt"] == "b"
    assert FakeEngine(lambda p: p.upper()).complete("hi").text == "HI"


def test_get_engine_reads_the_environment(monkeypatch):
    monkeypatch.setenv("HEPHAESTUS_LLM_URL", "http://127.0.0.1:9999/")
    assert engine.get_engine().url == "http://127.0.0.1:9999"


def test_prompt_task_through_the_queue(db_path):
    fake = FakeEngine(["hello back"])
    engine.set_engine(fake)
    with Client("sernet", db_path) as client:
        job_id = client.submit("prompt", "hello", {"system": "s", "max_tokens": 9})
        worker.run(db_path, stop_when_idle=True)
        job = client.get(job_id)
    assert job.status == jobs.DONE
    assert job.result["text"] == "hello back"
    assert fake.calls[0]["system"] == "s" and fake.calls[0]["max_tokens"] == 9


def test_prompt_task_fails_cleanly_when_server_is_down(db_path):
    engine.set_engine(ServerEngine("http://127.0.0.1:1"))
    with Client("sernet", db_path) as client:
        job_id = client.submit("prompt", "hello")
        worker.run(db_path, stop_when_idle=True)
        job = client.get(job_id)
    assert job.status == jobs.FAILED
    assert "llama-server running" in job.error


def test_check_command(server, capsys):
    assert engine.main(["--url", server]) == 0
    assert "OK" in capsys.readouterr().out
    assert engine.main(["--url", "http://127.0.0.1:1"]) == 1
    assert "NOT READY" in capsys.readouterr().out


def test_model_name_is_sent_when_set(server):
    ServerEngine(server, model="qwen-2b").complete("x")
    assert Handler.seen[0][1]["model"] == "qwen-2b"
    ServerEngine(server).complete("x")
    assert "model" not in Handler.seen[1][1]
    assert ServerEngine(server, model="qwen-2b").identity() == "qwen-2b"
