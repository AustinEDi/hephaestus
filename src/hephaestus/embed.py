"""The embedder: turns text into a vector, so similar texts get close vectors.

Used by the semantic cache (is this document a near-copy of one already
done?) and the entity matcher (is "ACME Supplies" the company we know as
"Acme Supplies (Pty) Ltd"?). It is off unless HEPHAESTUS_EMBED_URL is set, and
everything that uses it works without it.

The real embedder is a tiny model (bge-small, 37 MB) in its own llama-server,
so it stays loaded next to the language models:

    llama-server -m bge-small-en-v1.5-q8_0.gguf --embeddings --pooling cls \
        -c 512 -ub 512 -np 1 -t 1 --host 127.0.0.1 --port 8082
    export HEPHAESTUS_EMBED_URL=http://127.0.0.1:8082

Vectors from the server are unit length, so cosine similarity is a dot product.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.error
import urllib.request
from array import array
from typing import List, Optional, Sequence

EMBED_CHARS = 1500  # text beyond this is not embedded (the model reads ~512 tokens)
DEFAULT_TIMEOUT = 60.0


class EmbedError(RuntimeError):
    """The embedder could not be reached or gave an unusable reply."""


class Embedder:
    name = "embedder"

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        raise NotImplementedError

    def identity(self) -> str:
        """Which model makes the vectors ("" if unknown); part of cache keys."""
        return ""


class ServerEmbedder(Embedder):
    name = "llama-server"

    def __init__(self, url: str, timeout: float = DEFAULT_TIMEOUT):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _call(self, path: str, body: Optional[dict]) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.url + path, data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if body is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            raise EmbedError(f"embedding server returned HTTP {exc.code}") from None
        except (urllib.error.URLError, OSError):
            raise EmbedError(
                f"cannot reach the embedding server at {self.url}"
            ) from None
        except ValueError:
            raise EmbedError("embedding server sent a reply that is not JSON") from None

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        clipped = [t[:EMBED_CHARS] or " " for t in texts]
        reply = self._call("/v1/embeddings", {"input": clipped})
        try:
            rows = sorted(reply["data"], key=lambda r: r.get("index", 0))
            vectors = [[float(x) for x in r["embedding"]] for r in rows]
        except (KeyError, TypeError, ValueError):
            raise EmbedError("embedding server reply has no vectors") from None
        if len(vectors) != len(clipped):
            raise EmbedError("embedding server returned the wrong number of vectors")
        return [_unit(v) for v in vectors]

    def identity(self) -> str:
        try:
            return str(self._call("/v1/models", None)["data"][0]["id"])
        except (EmbedError, KeyError, IndexError, TypeError):
            return ""


class FakeEmbedder(Embedder):
    """Deterministic stand-in for tests: hashed character trigrams."""

    name = "fake"

    def __init__(self, dims: int = 64):
        self.dims = dims
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        self.calls += 1
        out = []
        for text in texts:
            vec = [0.0] * self.dims
            t = " " + " ".join(text.lower().split()) + " "
            for i in range(len(t) - 2):
                h = hashlib.md5(t[i:i + 3].encode()).digest()
                vec[h[0] % self.dims] += 1.0
            out.append(_unit(vec))
        return out

    def identity(self) -> str:
        return "fake-embed"


def _unit(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return vec if norm == 0 else [x / norm for x in vec]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def pack(vec: Sequence[float]) -> bytes:
    return array("f", vec).tobytes()


def unpack(blob: bytes) -> List[float]:
    out = array("f")
    out.frombytes(blob)
    return list(out)


_embedder: Optional[Embedder] = None
_disabled = False


def get_embedder() -> Optional[Embedder]:
    """The embedder, or None when none is configured."""
    global _embedder
    if _disabled:
        return None
    if _embedder is None:
        url = os.environ.get("HEPHAESTUS_EMBED_URL")
        if url:
            _embedder = ServerEmbedder(url)
    return _embedder


def set_embedder(embedder: Optional[Embedder]) -> None:
    """Use `embedder` from now on; None goes back to the environment. For tests."""
    global _embedder, _disabled
    _embedder = embedder
    _disabled = False
