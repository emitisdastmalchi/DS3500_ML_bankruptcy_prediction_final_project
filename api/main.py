import logging
from datetime import date
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from api import history_db, model_eval
from api.schemas import CompanyRatios, HistoryResponse, PredictionResult, ratio_cols

model_path = Path(__file__).resolve().parent.parent / "models" / "model.joblib"

app = FastAPI(title="Bankruptcy Prediction API")

try:
    model = joblib.load(model_path)
except FileNotFoundError:
    model = None


def risk_level(p: float) -> str:
    if p >= 0.7:
        return "high"
    if p >= 0.4:
        return "medium"
    return "low"


@app.post("/predict", response_model=PredictionResult)
def predict(ratios: CompanyRatios):
    if model is None:
        raise HTTPException(status_code=503, detail="model not found, run train_model.py first")
    row = pd.DataFrame([ratios.model_dump()])[ratio_cols]
    probability = float(model.predict_proba(row)[0, 1])
    result = {"probability": round(probability, 4), "risk_level": risk_level(probability)}

    # Feature 2 (Sophia): save every prediction to SQLite.
    # If saving fails, the user still gets their prediction.
    try:
        history_db.save_prediction(ratios.model_dump(), result["probability"], result["risk_level"])
    except Exception:
        logging.exception("Could not save prediction to history")

    return result


# Feature 2 (Sophia): prediction history
@app.get("/history", response_model=HistoryResponse)
def get_history(
    level: Optional[Literal["low", "medium", "high"]] = Query(None, alias="risk_level"),
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    limit: int = Query(50, ge=1, le=500),
):
    if start_date and end_date and start_date > end_date:
        raise HTTPException(status_code=422, detail="start_date must be on or before end_date")
    rows = history_db.get_history(level, start_date, end_date, limit)
    return {"count": len(rows), "predictions": rows}


# Feature 3 (Risha): model evaluation (/model/metrics and /explain)
app.include_router(model_eval.router)