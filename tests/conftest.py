import os

import pytest

from hephaestus import jobs


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


@pytest.fixture
def conn(db_path):
    connection = jobs.connect(db_path)
    yield connection
    connection.close()


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Tests must not depend on the HEPHAESTUS_* variables in your shell."""
    for name in list(os.environ):
        if name.startswith("HEPHAESTUS_"):
            monkeypatch.delenv(name)
