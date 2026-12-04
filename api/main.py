from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from api.schemas import CompanyRatios, PredictionResult, ratio_cols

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
    return {"probability": round(probability, 4), "risk_level": risk_level(probability)}