import pytest

from hephaestus.chunker import approx_tokens, chunk_text


def test_empty_and_whitespace_give_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("  \n\t ") == []


def test_short_text_is_one_chunk():
    chunks = chunk_text("Hello there.")
    assert len(chunks) == 1
    assert (chunks[0].index, chunks[0].start, chunks[0].end) == (0, 0, 12)


def test_chunks_are_exact_slices_and_join_back():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 30 for i in range(20))
    chunks = chunk_text(text, max_chars=300)
    assert len(chunks) > 3
    for c in chunks:
        assert c.text == text[c.start : c.end]
        assert len(c.text) <= 300
    assert "".join(c.text for c in chunks) == text
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_prefers_paragraph_breaks():
    a = "A" * 30 + ". " + "b" * 40
    text = a + "\n\n" + "c" * 80
    chunks = chunk_text(text, max_chars=100)
    assert chunks[0].text.rstrip() == a


def test_falls_back_to_line_then_sentence_then_word():
    lines = "x" * 40 + "\n" + "y" * 40 + "\n" + "z" * 40
    assert chunk_text(lines, max_chars=90)[0].text == "x" * 40 + "\n" + "y" * 40 + "\n"
    sentences = "Aaa bbb ccc. " * 10
    first = chunk_text(sentences, max_chars=60)[0].text
    assert first.endswith(". ")
    words = "word " * 40
    first = chunk_text(words, max_chars=62)[0].text
    assert first.endswith(" ") and len(first) <= 62


def test_hard_cut_when_no_boundary():
    chunks = chunk_text("a" * 250, max_chars=100)
    assert [len(c.text) for c in chunks] == [100, 100, 50]


def test_whitespace_only_tail_is_merged():
    text = "a" * 60 + "\n\n\n\n\n\n"
    chunks = chunk_text(text, max_chars=60)
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_overlap_repeats_text_at_word_starts():
    text = " ".join(f"w{i:03d}" for i in range(120))
    chunks = chunk_text(text, max_chars=100, overlap_chars=20)
    assert len(chunks) > 2
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.start < prev.end
        assert nxt.start > prev.start
        assert text[nxt.start - 1] == " "
    assert chunks[-1].end == len(text)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_chars": 10},
        {"max_chars": 100, "overlap_chars": -1},
        {"max_chars": 100, "overlap_chars": 50},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        chunk_text("some text " * 20, **kwargs)


def test_approx_tokens():
    assert approx_tokens("") == 0
    assert approx_tokens("abcd") == 1
    assert approx_tokens("abcde") == 2


def test_unicode_offsets_are_character_offsets():
    text = "Ünï côdé. " * 30
    chunks = chunk_text(text, max_chars=80)
    assert "".join(c.text for c in chunks) == text
    assert all(c.text == text[c.start : c.end] for c in chunks)
