import pytest

from hephaestus import tasks


def test_defaults_are_version_1_and_30_days():
    @tasks.register("t_defaults")
    def _task(text, params):
        return text

    task = tasks.get("t_defaults")
    assert task.name == "t_defaults"
    assert task.func is _task
    assert task.version == 1
    assert task.ttl_seconds == 30 * 86400


def test_version_and_lifetime_can_be_set():
    @tasks.register("t_custom", version=3, ttl_days=0.5)
    def _task(text, params):
        return text

    task = tasks.get("t_custom")
    assert task.version == 3
    assert task.ttl_seconds == 43200


def test_a_name_cannot_be_registered_twice():
    with pytest.raises(ValueError):
        tasks.register("echo")(lambda text, params: text)


@pytest.mark.parametrize("kwargs", [{"version": 0}, {"ttl_days": -1}])
def test_bad_version_or_lifetime_is_refused(kwargs):
    with pytest.raises(ValueError):
        tasks.register("t_bad", **kwargs)


def test_unknown_task_is_none():
    assert tasks.get("no_such_task") is None


def test_dummy_tasks_are_listed():
    assert {"echo", "count_words"} <= set(tasks.names())
