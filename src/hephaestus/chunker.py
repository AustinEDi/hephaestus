"""Chunker: split long text into pieces small enough for a small model.

    chunks = chunk_text(text, max_chars=4000)

Each Chunk is an exact slice of the original: text == original[start:end]. So a
value found inside a chunk can always be traced back to its place in the
document. Without overlap, joining the chunk texts gives back the original.

How the cut is chosen (simple on purpose): a chunk may be at most `max_chars`
long and, except for the last one, longer than half of that. Inside that
window the cut goes at the latest natural boundary of the best kind available:

    1. a blank line (paragraph break)
    2. a line break
    3. the end of a sentence
    4. a space between words
    5. failing all of those, a hard cut at max_chars

`overlap_chars` repeats the end of one chunk at the start of the next (cut at a
word start), which helps summaries across a boundary. Leave it at 0 for
extraction, where a repeat would read as a duplicate.

Size is measured in characters. For English text about 4 characters is 1 token
(`approx_tokens`), so 4000 characters is roughly 1000 tokens.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from typing import List, Optional, Sequence

MIN_CHARS = 40

_PARAGRAPH = re.compile(r"\n[ \t]*\n\s*")
_LINE = re.compile(r"\n")
_SENTENCE = re.compile(r"[.!?]['\")\]]*[ \t]+(?=\S)")
_WORD = re.compile(r"\s+")
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int
    end: int
    text: str


def approx_tokens(text: str) -> int:
    """Rough token count: one token per 4 characters, rounded up."""
    return -(-len(text) // 4)


def _cut_positions(text: str) -> List[List[int]]:
    """Possible cut points per boundary kind, best kind first, each sorted."""
    return [
        [m.end() for m in pattern.finditer(text)]
        for pattern in (_PARAGRAPH, _LINE, _SENTENCE, _WORD)
    ]


def _best_cut(levels: Sequence[List[int]], low: int, high: int) -> Optional[int]:
    """The latest cut in (low, high] of the best kind that has one."""
    for cuts in levels:
        i = bisect_right(cuts, high) - 1
        if i >= 0 and cuts[i] > low:
            return cuts[i]
    return None


def _next_start(text: str, start: int, end: int, overlap: int) -> int:
    if overlap <= 0:
        return end
    candidate = end - overlap
    gap = _WHITESPACE.search(text, candidate, end)
    if gap:  # begin the next chunk at a word start, not in the middle of one
        candidate = gap.end()
    return candidate if start < candidate < end else end


def chunk_text(
    text: str, max_chars: int = 4000, overlap_chars: int = 0
) -> List[Chunk]:
    """Split text into chunks of at most max_chars characters."""
    if max_chars < MIN_CHARS:
        raise ValueError(f"max_chars must be at least {MIN_CHARS}")
    if not 0 <= overlap_chars < max_chars // 2:
        raise ValueError("overlap_chars must be 0 or more and below max_chars / 2")
    if not text.strip():
        return []

    levels = _cut_positions(text)
    chunks: List[Chunk] = []
    start, length = 0, len(text)
    while start < length:
        limit = start + max_chars
        if limit >= length:
            end = length
        else:
            end = _best_cut(levels, start + max_chars // 2, limit) or limit
            if not text[end:].strip():  # never leave a whitespace-only tail
                end = length
        chunks.append(Chunk(len(chunks), start, end, text[start:end]))
        if end >= length:
            break
        start = _next_start(text, start, end, overlap_chars)
    return chunks
