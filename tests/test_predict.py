from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

valid_input = {
    "debt_to_equity": 0.75,
    "liabilities_to_assets": 0.51,
    "current_ratio": 1.9,
    "working_capital_to_assets": 0.21,
    "roa": 0.02,
    "ebit_to_assets": 0.05,
    "retained_earnings_to_assets": -0.02,
    "market_value_to_liabilities": 2.27,
    "sales_to_assets": 0.89,
}


def test_valid_input_returns_probability():
    r = client.post("/predict", json=valid_input)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}


def test_missing_field_returns_422():
    bad = {k: v for k, v in valid_input.items() if k != "roa"}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_negative_current_ratio_returns_422():
    bad = {**valid_input, "current_ratio": -1}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_struggling_company_scores_higher_than_healthy():
    struggling = {
        **valid_input,
        "debt_to_equity": -5,
        "current_ratio": 0.3,
        "roa": -0.5,
        "retained_earnings_to_assets": -3,
    }
    healthy = client.post("/predict", json=valid_input).json()["probability"]
    risky = client.post("/predict", json=struggling).json()["probability"]
    assert risky > healthy