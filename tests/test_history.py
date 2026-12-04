"""Tests for Feature 2: Prediction History (Sophia)."""
import pytest
from fastapi.testclient import TestClient

from api import history_db
from api.main import app

client = TestClient(app)

VALID_INPUT = {
    "debt_to_equity": 1.2,
    "liabilities_to_assets": 0.55,
    "current_ratio": 1.5,
    "working_capital_to_assets": 0.15,
    "roa": 0.04,
    "ebit_to_assets": 0.07,
    "retained_earnings_to_assets": 0.2,
    "market_value_to_liabilities": 1.8,
    "sales_to_assets": 0.9,
}


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Point every test at a fresh, empty database so tests never touch real data."""
    monkeypatch.setattr(history_db, "DB_PATH", tmp_path / "test_predictions.db")


def test_prediction_is_saved_to_history():
    pred = client.post("/predict", json=VALID_INPUT)
    assert pred.status_code == 200

    resp = client.get("/history")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 1
    saved = body["predictions"][0]
    assert saved["probability"] == pytest.approx(pred.json()["probability"])
    assert saved["risk_level"] == pred.json()["risk_level"]
    assert saved["debt_to_equity"] == pytest.approx(1.2)


def test_filter_by_risk_level():
    history_db.save_prediction(VALID_INPUT, 0.2, "low")
    history_db.save_prediction(VALID_INPUT, 0.9, "high")

    rows = client.get("/history", params={"risk_level": "high"}).json()["predictions"]
    assert len(rows) == 1
    assert rows[0]["risk_level"] == "high"


def test_limit_returns_newest_first():
    for prob in (0.1, 0.5, 0.9):
        history_db.save_prediction(VALID_INPUT, prob, "low")

    rows = client.get("/history", params={"limit": 2}).json()["predictions"]
    assert len(rows) == 2
    assert rows[0]["probability"] == pytest.approx(0.9)


def test_invalid_risk_level_returns_422():
    assert client.get("/history", params={"risk_level": "extreme"}).status_code == 422


def test_start_after_end_returns_422():
    params = {"start_date": "2026-12-10", "end_date": "2026-12-01"}
    assert client.get("/history", params=params).status_code == 422