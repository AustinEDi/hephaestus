import pytest

from hephaestus import cache


def key(**overrides):
    args = {"task": "echo", "version": 1, "params": {}, "text": "hello", "model": ""}
    args.update(overrides)
    return cache.make_key(**args)


def test_key_is_a_stable_sha256_hex_string():
    assert key() == key()
    assert len(key()) == 64


def test_key_ignores_the_order_of_params():
    assert key(params={"a": 1, "b": 2}) == key(params={"b": 2, "a": 1})


@pytest.mark.parametrize(
    "change",
    [
        {"task": "count_words"},
        {"version": 2},
        {"params": {"a": 1}},
        {"text": "hello!"},
        {"model": "tiny"},
    ],
)
def test_key_changes_when_anything_that_matters_changes(change):
    assert key(**change) != key()


def test_put_then_get_returns_the_value(conn):
    cache.put(conn, "k", "echo", {"a": 1}, 60, now=1000)
    assert cache.get(conn, "k", now=1010) == (True, {"a": 1})


def test_unknown_key_is_a_miss(conn):
    assert cache.get(conn, "nope") == (False, None)


def test_a_stored_none_is_still_a_hit(conn):
    cache.put(conn, "k", "echo", None, 60, now=1000)
    assert cache.get(conn, "k", now=1001) == (True, None)


def test_expired_entries_are_not_returned(conn):
    cache.put(conn, "k", "echo", "v", 60, now=1000)
    assert cache.get(conn, "k", now=1059.9) == (True, "v")
    assert cache.get(conn, "k", now=1060) == (False, None)


def test_put_replaces_an_older_entry(conn):
    cache.put(conn, "k", "echo", "old", 60, now=1000)
    cache.put(conn, "k", "echo", "new", 60, now=1000)
    assert cache.get(conn, "k", now=1001) == (True, "new")
    assert cache.stats(conn)["entries"] == 1


def test_hits_are_counted(conn):
    cache.put(conn, "k", "echo", "v", 60, now=1000)
    cache.get(conn, "k", now=1001)
    cache.get(conn, "k", now=1002)
    cache.get(conn, "missing", now=1002)
    assert cache.stats(conn) == {"entries": 1, "hits": 2}


def test_purge_expired_removes_only_expired_entries(conn):
    cache.put(conn, "old", "echo", "v", 10, now=1000)
    cache.put(conn, "fresh", "echo", "v", 1000, now=1000)
    assert cache.purge_expired(conn, now=1100) == 1
    assert cache.get(conn, "fresh", now=1100)[0] is True
    assert cache.get(conn, "old", now=1100)[0] is False


def test_clear_removes_everything_or_one_task(conn):
    cache.put(conn, "a", "echo", "v", 60)
    cache.put(conn, "b", "count_words", "v", 60)
    assert cache.clear(conn, task="echo") == 1
    assert cache.stats(conn)["entries"] == 1
    assert cache.clear(conn) == 1
    assert cache.stats(conn)["entries"] == 0


def test_the_input_text_is_never_stored_in_the_cache(conn):
    text = "very-secret-client-text"
    cache.put(conn, key(text=text), "echo", "a result", 60)
    assert text not in "\n".join(conn.iterdump())
