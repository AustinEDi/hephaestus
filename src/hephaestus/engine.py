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
    HEPHAESTUS_MODEL_A      model name to ask for on tier A (llama-server router
                            mode); leave unset if the server runs one model

Two tiers (optional): tier A is the small, fast model that tries every job; tier
B is the bigger one that only retries jobs whose result failed its checks.
Tier B exists when one of these is set:
    HEPHAESTUS_MODEL_B      model name on the same server (router mode)
    HEPHAESTUS_LLM_URL_B    a different server (another phone, the laptop)
Tasks never choose a tier; the worker does (see worker.py).

`FakeEngine` is for tests: it returns scripted answers and needs no model.
Prompts and answers are never logged.
"""

from __future__ import annotations

import argparse
import contextlib
import contextvars
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Union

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

    def __init__(
        self,
        url: str = DEFAULT_URL,
        timeout: float = DEFAULT_TIMEOUT,
        model: Optional[str] = None,
    ):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.model = model  # asked for by name when the server hosts several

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
        if self.model:
            return self.model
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
        if self.model:
            body["model"] = self.model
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


TIER_A = "A"
TIER_B = "B"

_engines: Dict[str, Engine] = {}
_tier: "contextvars.ContextVar[str]" = contextvars.ContextVar(
    "hephaestus_tier", default=TIER_A
)


def _from_environment(tier: str) -> Optional[Engine]:
    timeout = float(os.environ.get("HEPHAESTUS_LLM_TIMEOUT", DEFAULT_TIMEOUT))
    url = os.environ.get("HEPHAESTUS_LLM_URL", DEFAULT_URL)
    if tier == TIER_A:
        return ServerEngine(url, timeout, os.environ.get("HEPHAESTUS_MODEL_A"))
    url_b = os.environ.get("HEPHAESTUS_LLM_URL_B")
    model_b = os.environ.get("HEPHAESTUS_MODEL_B")
    if not url_b and not model_b:
        return None
    return ServerEngine(url_b or url, timeout, model_b)


def _engine_for(tier: str) -> Optional[Engine]:
    if tier not in _engines:
        engine = _from_environment(tier)
        if engine is None:
            return None
        _engines[tier] = engine
    return _engines[tier]


def get_engine() -> Engine:
    """The engine tasks should use: tier A, or tier B inside `use_tier("B")`."""
    engine = _engine_for(_tier.get())
    if engine is None:
        raise EngineError("tier B is not configured")
    return engine


def has_tier_b() -> bool:
    """Is a second, bigger model configured for retries?"""
    return _engine_for(TIER_B) is not None


@contextlib.contextmanager
def use_tier(tier: str) -> Iterator[None]:
    """Run the enclosed code against tier "A" or "B"."""
    if tier not in (TIER_A, TIER_B):
        raise ValueError("tier must be 'A' or 'B'")
    token = _tier.set(tier)
    try:
        yield
    finally:
        _tier.reset(token)


def routing_identity() -> str:
    """The models that may answer a job, for the cache key ("" if unknown).

    A result can come from either tier, so the key names both: results made
    under one pair of models are never served under another.
    """
    with use_tier(TIER_A):
        a = get_engine().identity()
    if not a:
        return ""
    if not has_tier_b():
        return a
    with use_tier(TIER_B):
        b = get_engine().identity()
    return f"{a}>{b}" if b else ""


def set_engine(engine: Optional[Engine], tier: str = TIER_A) -> None:
    """Use `engine` for `tier` from now on. `set_engine(None)` forgets every
    engine and goes back to the environment (tier B off unless configured).
    For tests."""
    if engine is None:
        _engines.clear()
    else:
        _engines[tier] = engine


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
