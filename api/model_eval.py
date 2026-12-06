"""Feature 3 (Risha): model evaluation endpoints.

The numbers are computed offline by evaluate_models.py and saved to models/metrics.json.
The API keeps the parsed file in memory and only re-reads it when the file changes.
"""
import json
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException

metrics_path = Path(__file__).resolve().parent.parent / "models" / "metrics.json"

router = APIRouter()

# cache: the parsed metrics plus the file's modified time when we read it
_cache = {"mtime": None, "data": None}


def load_results():
    """return the saved metrics, re-reading the file only if it changed since last time"""
    try:
        mtime = metrics_path.stat().st_mtime
    except FileNotFoundError:
        raise HTTPException(
            status_code=503, detail="metrics not found, run python evaluate_models.py first"
        )
    if _cache["mtime"] != mtime:
        try:
            with open(metrics_path) as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            raise HTTPException(
                status_code=503, detail="metrics file is unreadable, re-run evaluate_models.py"
            )
        _cache["mtime"] = mtime
        _cache["data"] = data
    return _cache["data"]


@router.get("/model/metrics")
def model_metrics():
    """accuracy, precision, recall, F1, ROC-AUC, PR-AUC and confusion matrix for every model"""
    results = load_results()
    return {"test_set": results["test_set"], "models": results["models"]}


@router.get("/explain")
def explain(model: Optional[Literal["logistic_regression", "random_forest"]] = None):
    """which ratios drive the predictions (optionally for just one model)"""
    results = load_results()
    importance = results["importance"]
    if model is not None:
        importance = {model: importance[model]}
    return {"importance": importance, "coefficients": results["coefficients"]}
