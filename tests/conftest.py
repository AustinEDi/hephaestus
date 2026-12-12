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
