import pytest

from api import history_db


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """point every test at a fresh, empty database so tests never touch real data"""
    monkeypatch.setattr(history_db, "DB_PATH", tmp_path / "test_predictions.db")