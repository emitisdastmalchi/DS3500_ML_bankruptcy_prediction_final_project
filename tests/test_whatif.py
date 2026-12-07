"""Tests for Feature 4: Company Lookup and What-If Simulator (Joshua)."""
import os

import pytest
from fastapi.testclient import TestClient

from api import companies_db, history_db
from api.main import app
from api.schemas import ratio_cols

client = TestClient(app)

HEALTHY = {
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
DISTRESSED = {
    "debt_to_equity": -5.0,
    "liabilities_to_assets": 1.5,
    "current_ratio": 0.3,
    "working_capital_to_assets": -0.4,
    "roa": -0.5,
    "ebit_to_assets": -0.3,
    "retained_earnings_to_assets": -3.0,
    "market_value_to_liabilities": 0.1,
    "sales_to_assets": 0.5,
}

# (company, year, ratios, bankrupt_next_year)
ROWS = [
    ("C_1", 2015, HEALTHY, 0),
    ("C_1", 2016, HEALTHY, 0),
    ("C_2", 2014, HEALTHY, 0),
    ("C_2", 2015, HEALTHY, 0),
    ("C_2", 2016, DISTRESSED, 1),  # C_2 went bankrupt after 2016
    ("C_10", 2016, HEALTHY, 0),
    ("CX15", 2016, HEALTHY, 0),  # matches "C_1" only if "_" were treated as a wildcard
]


def write_csv(path, rows):
    lines = [",".join(["company_name", "year", *ratio_cols, "bankrupt_next_year"])]
    for name, year, ratios, bankrupt in rows:
        lines.append(",".join([name, str(year), *(str(ratios[c]) for c in ratio_cols), str(bankrupt)]))
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture(autouse=True)
def temp_data(tmp_path, monkeypatch):
    """Use a small CSV and temporary databases so tests never touch real data."""
    csv_path = tmp_path / "companies.csv"
    write_csv(csv_path, ROWS)
    monkeypatch.setattr(companies_db, "CSV_PATH", csv_path)
    monkeypatch.setattr(companies_db, "DB_PATH", tmp_path / "companies.db")
    monkeypatch.setattr(history_db, "DB_PATH", tmp_path / "predictions.db")
    return csv_path


def test_unknown_company_returns_404():
    assert client.get("/companies/C_999").status_code == 404
    r = client.post("/companies/C_999/whatif", json={"year": 2016, "changes": {}})
    assert r.status_code == 404


def test_company_lookup_returns_years_and_scores():
    r = client.get("/companies/C_2")
    assert r.status_code == 200
    body = r.json()
    assert body["company_name"] == "C_2"
    assert body["went_bankrupt"] is True

    years = body["years"]
    assert [y["year"] for y in years] == [2014, 2015, 2016]
    assert [y["bankrupt_next_year"] for y in years] == [False, False, True]
    assert years[2]["current_ratio"] == DISTRESSED["current_ratio"]
    for y in years:
        assert 0 <= y["probability"] <= 1
        assert y["risk_level"] in {"low", "medium", "high"}
    # the distressed final year scores higher than the healthy years before it
    assert years[2]["probability"] > years[0]["probability"]


def test_search_matches_names_literally_in_natural_order():
    r = client.get("/companies", params={"search": "c_1"})
    assert r.status_code == 200
    names = [c["company_name"] for c in r.json()["companies"]]
    assert names == ["C_1", "C_10"]  # case-insensitive, "_" is literal, C_1 before C_10


def test_bankrupt_only_filter():
    r = client.get("/companies", params={"bankrupt_only": True})
    assert r.status_code == 200
    assert r.json() == {
        "count": 1,
        "companies": [
            {"company_name": "C_2", "first_year": 2014, "last_year": 2016, "num_years": 3, "went_bankrupt": True}
        ],
    }


def test_changing_input_changes_prediction():
    changes = {"market_value_to_liabilities": 5.0, "current_ratio": 2.5}
    r = client.post("/companies/C_2/whatif", json={"year": 2016, "changes": changes})
    assert r.status_code == 200
    body = r.json()

    assert body["original_ratios"] == DISTRESSED
    assert body["adjusted_ratios"] == {**DISTRESSED, **changes}
    # more market value per dollar of debt and more liquidity both lower the risk
    assert body["adjusted"]["probability"] < body["original"]["probability"]
    assert body["change"] == pytest.approx(
        body["adjusted"]["probability"] - body["original"]["probability"], abs=1e-4
    )


def test_no_changes_scores_the_same_as_predict():
    r = client.post("/companies/C_2/whatif", json={"year": 2016})
    assert r.status_code == 200
    body = r.json()
    assert body["adjusted"] == body["original"]
    assert body["change"] == 0

    predicted = client.post("/predict", json=DISTRESSED).json()
    assert body["original"] == predicted


def test_whatif_does_not_save_to_history():
    client.post("/companies/C_2/whatif", json={"year": 2016, "changes": {"current_ratio": 3.0}})
    client.get("/companies/C_2")
    assert client.get("/history").json()["count"] == 0


def test_unknown_year_returns_404():
    r = client.post("/companies/C_2/whatif", json={"year": 1990, "changes": {}})
    assert r.status_code == 404
    assert "2014, 2015, 2016" in r.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        '{"year": 2016, "changes": {"current_ratio": -1}}',  # breaks the same rule as /predict
        '{"year": 2016, "changes": {"not_a_ratio": 1}}',
        '{"year": 2016, "changes": {"roa": NaN}}',
        '{"year": 2016, "changes": {"roa": Infinity}}',
        '{"year": 2016, "surprise": 1}',
        '{"changes": {}}',
    ],
)
def test_invalid_whatif_request_returns_422(body):
    r = client.post("/companies/C_2/whatif", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_reloads_when_csv_changes(temp_data):
    assert client.get("/companies/C_3").status_code == 404

    write_csv(temp_data, ROWS + [("C_3", 2016, HEALTHY, 0)])
    later = temp_data.stat().st_mtime_ns + 1_000_000_000  # make sure the modified time changes
    os.utime(temp_data, ns=(later, later))

    assert client.get("/companies/C_3").status_code == 200


def test_missing_company_data_returns_503(tmp_path, monkeypatch):
    monkeypatch.setattr(companies_db, "CSV_PATH", tmp_path / "missing.csv")
    assert client.get("/companies").status_code == 503
    assert client.get("/companies/C_1").status_code == 503
