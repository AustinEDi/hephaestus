"""The engine: the one place Hephaestus talks to a language model.

Everything model-based (extract, summarize, ...) calls `get_engine().complete(...)`
and nothing else, so the model can be swapped without touching any task.

The real engine (`ServerEngine`) talks to a local `llama-server` (from
llama.cpp) over HTTP on 127.0.0.1. Why a separate server and not a Python
binding: nothing to compile inside Python, the model's memory is released when
the server stops, and Hephaestus itself stays standard-library only.

Start the server (in Termux, one model at a time):

    llama-server -m ~/models/model.gguf -c 4096 --host 127.0.0.1 --port 8080

Check the connection and speed:

    python -m hephaestus.engine            (or: hephaestus-check)

Settings (environment variables):
    HEPHAESTUS_LLM_URL      server address, default http://127.0.0.1:8080
    HEPHAESTUS_LLM_TIMEOUT  seconds to wait for one answer, default 300

`FakeEngine` is for tests: it returns scripted answers and needs no model.
Prompts and answers are never logged.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Union

DEFAULT_URL = "http://127.0.0.1:8080"
DEFAULT_TIMEOUT = 300.0

_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_OPEN_THINK = re.compile(r"<think>.*\Z", re.DOTALL)


class EngineError(RuntimeError):
    """The model could not be reached or gave an unusable reply."""


@dataclass(frozen=True)
class Completion:
    text: str
    tokens_in: int
    tokens_out: int
    seconds: float
    finished: bool  # False if the answer was cut off at max_tokens


def clean_answer(text: str) -> str:
    """Remove any <think>...</think> block (also an unfinished one) and trim."""
    return _OPEN_THINK.sub("", _THINK.sub("", text)).strip()


class Engine:
    """What every engine offers. Subclasses implement `complete` and `healthy`."""

    name = "engine"

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> Completion:
        raise NotImplementedError

    def healthy(self) -> bool:
        raise NotImplementedError

    def identity(self) -> str:
        """Which model answers ("" if unknown). Part of every model task's
        cache key, so results made by one model are never served for another."""
        return ""


class ServerEngine(Engine):
    """A llama.cpp `llama-server` reached through its OpenAI-style HTTP API."""

    name = "llama-server"

    def __init__(self, url: str = DEFAULT_URL, timeout: float = DEFAULT_TIMEOUT):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _call(self, path: str, body: Optional[dict], timeout: float) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if body is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            raise EngineError(f"model server returned HTTP {exc.code}") from None
        except (urllib.error.URLError, OSError) as exc:
            raise EngineError(
                f"cannot reach the model server at {self.url} "
                f"({type(exc).__name__}); is llama-server running?"
            ) from None
        try:
            return json.loads(raw)
        except ValueError:
            raise EngineError("model server sent a reply that is not JSON") from None

    def healthy(self) -> bool:
        try:
            reply = self._call("/health", None, timeout=5)
        except EngineError:
            return False
        return reply.get("status", "ok") == "ok"

    def identity(self) -> str:
        try:
            reply = self._call("/v1/models", None, timeout=5)
            return str(reply["data"][0]["id"])
        except (EngineError, KeyError, IndexError, TypeError):
            return ""

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> Completion:
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body: Dict[str, Any] = {
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
            # Qwen3.x models can "think" first; for fast, checkable jobs we
            # want the answer only. Servers or models without this ignore it.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": json_schema},
            }
        started = time.monotonic()
        reply = self._call("/v1/chat/completions", body, timeout=self.timeout)
        seconds = time.monotonic() - started
        try:
            choice = reply["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise EngineError("model server reply has no answer in it") from None
        usage = reply.get("usage") or {}
        return Completion(
            text=clean_answer(text),
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=int(usage.get("completion_tokens", 0)),
            seconds=seconds,
            finished=choice.get("finish_reason") != "length",
        )


Script = Union[List[str], Callable[[str], str]]


class FakeEngine(Engine):
    """Scripted answers for tests. `script` is a list (used in order, the last
    one repeats) or a function prompt -> answer. Records every call."""

    name = "fake"

    def __init__(self, script: Script = ("ok",)):
        self.script = script
        self.calls: List[Dict[str, Any]] = []

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> Completion:
        self.calls.append(
            {"prompt": prompt, "system": system, "max_tokens": max_tokens,
             "temperature": temperature, "json_schema": json_schema}
        )
        if callable(self.script):
            text = self.script(prompt)
        else:
            text = self.script[min(len(self.calls), len(self.script)) - 1]
        return Completion(text, len(prompt) // 4, len(text) // 4, 0.0, True)

    def healthy(self) -> bool:
        return True

    def identity(self) -> str:
        return "fake"


_current: Optional[Engine] = None


def get_engine() -> Engine:
    """The engine tasks should use (created from the environment on first use)."""
    global _current
    if _current is None:
        _current = ServerEngine(
            os.environ.get("HEPHAESTUS_LLM_URL", DEFAULT_URL),
            float(os.environ.get("HEPHAESTUS_LLM_TIMEOUT", DEFAULT_TIMEOUT)),
        )
    return _current


def set_engine(engine: Optional[Engine]) -> None:
    """Use `engine` from now on (None goes back to the default). For tests."""
    global _current
    _current = engine


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hephaestus-check",
        description="Check that the model server answers, and how fast.",
    )
    parser.add_argument("--url", help=f"server address (default {DEFAULT_URL})")
    args = parser.parse_args(argv)
    engine: Engine = (
        ServerEngine(args.url) if args.url else get_engine()
    )
    if not engine.healthy():
        print("NOT READY: the model server is not answering (or still loading).")
        print("Start it:  llama-server -m ~/models/<file>.gguf -c 4096 "
              "--host 127.0.0.1 --port 8080")
        return 1
    try:
        result = engine.complete(
            "Reply with exactly one word: pong", max_tokens=16
        )
    except EngineError as exc:
        print(f"FAILED: {exc}")
        return 1
    speed = result.tokens_out / result.seconds if result.seconds else 0.0
    print(f"OK: answered {result.text!r} in {result.seconds:.1f}s "
          f"({result.tokens_in} tokens in, {result.tokens_out} out, "
          f"{speed:.1f} tokens/s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
