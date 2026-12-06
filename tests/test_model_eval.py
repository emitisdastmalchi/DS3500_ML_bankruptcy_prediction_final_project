"""Tests for Feature 3: Model Evaluation (Risha)."""
import json
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import model_eval
from api.main import app
from evaluate_models import altman_z, score_model

client = TestClient(app)

model_keys = ["never_bankrupt", "altman_z", "logistic_regression", "random_forest"]
metric_keys = {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "confusion_matrix"}

sample_metrics = {
    "test_set": {"rows": 1000, "companies": 100, "bankrupt": 10, "base_rate": 0.01,
                 "train_rows": 4000, "threshold": 0.5, "altman_cutoff": 1.81},
    "models": {
        key: {"accuracy": 0.9, "precision": 0.1, "recall": 0.8, "f1": 0.2,
              "roc_auc": 0.8, "pr_auc": 0.05,
              "confusion_matrix": {"tn": 890, "fp": 100, "fn": 2, "tp": 8}}
        for key in model_keys
    },
    "importance": {
        "logistic_regression": [{"feature": "roa", "importance": 0.02}],
        "random_forest": [{"feature": "roa", "importance": 0.03}],
    },
    "coefficients": [{"feature": "roa", "coefficient": -0.5, "effect": "lowers risk"}],
}


@pytest.fixture
def fake_metrics(tmp_path, monkeypatch):
    """point the API at a small metrics file so tests don't depend on a trained model"""
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(sample_metrics))
    monkeypatch.setattr(model_eval, "metrics_path", path)
    model_eval._cache.update(mtime=None, data=None)
    return path


def test_metrics_have_expected_keys(fake_metrics):
    r = client.get("/model/metrics")
    assert r.status_code == 200
    body = r.json()
    assert set(body["models"]) == set(model_keys)
    for m in body["models"].values():
        assert metric_keys <= set(m)
    assert {"rows", "companies", "bankrupt", "base_rate"} <= set(body["test_set"])


def test_explain_returns_importances(fake_metrics):
    body = client.get("/explain").json()
    assert set(body["importance"]) == {"logistic_regression", "random_forest"}
    assert body["coefficients"][0]["effect"] in {"raises risk", "lowers risk"}

    only_rf = client.get("/explain", params={"model": "random_forest"}).json()
    assert set(only_rf["importance"]) == {"random_forest"}


def test_explain_unknown_model_returns_422(fake_metrics):
    assert client.get("/explain", params={"model": "magic"}).status_code == 422


def test_missing_metrics_file_returns_503(tmp_path, monkeypatch):
    monkeypatch.setattr(model_eval, "metrics_path", tmp_path / "nope.json")
    model_eval._cache.update(mtime=None, data=None)
    assert client.get("/model/metrics").status_code == 503


def test_cache_reloads_when_file_changes(fake_metrics):
    assert client.get("/model/metrics").json()["test_set"]["rows"] == 1000

    changed = json.loads(fake_metrics.read_text())
    changed["test_set"]["rows"] = 2222
    fake_metrics.write_text(json.dumps(changed))
    stat = fake_metrics.stat()
    os.utime(fake_metrics, (stat.st_atime, stat.st_mtime + 5))  # make sure the mtime differs

    assert client.get("/model/metrics").json()["test_set"]["rows"] == 2222


def test_altman_z_scores_healthy_above_distressed():
    ratios = ["working_capital_to_assets", "retained_earnings_to_assets", "ebit_to_assets",
              "market_value_to_liabilities", "sales_to_assets"]
    healthy = pd.DataFrame([[0.2, 0.3, 0.1, 2.0, 1.0]], columns=ratios)
    distressed = pd.DataFrame([[-0.2, -0.5, -0.1, 0.2, 0.5]], columns=ratios)
    assert altman_z(healthy)[0] == pytest.approx(3.19)
    assert altman_z(distressed)[0] < 1.81 < altman_z(healthy)[0]


def test_never_bankrupt_baseline_has_zero_recall_but_high_accuracy():
    y = np.array([0] * 98 + [1] * 2)
    zeros = np.zeros(100, dtype=int)
    m = score_model(y, zeros, zeros)
    assert m["recall"] == 0
    assert m["accuracy"] == pytest.approx(0.98)
    assert m["confusion_matrix"] == {"tn": 98, "fp": 0, "fn": 2, "tp": 0}


@pytest.mark.skipif(not model_eval.metrics_path.exists(),
                    reason="run python evaluate_models.py to create models/metrics.json")
def test_trained_models_beat_baselines():
    """uses the real metrics.json: both ML models must beat random guessing and 'never bankrupt'"""
    model_eval._cache.update(mtime=None, data=None)
    body = client.get("/model/metrics").json()
    base_rate = body["test_set"]["base_rate"]
    never = body["models"]["never_bankrupt"]["recall"]
    for key in ["logistic_regression", "random_forest"]:
        assert body["models"][key]["pr_auc"] > base_rate
        assert body["models"][key]["recall"] > never
