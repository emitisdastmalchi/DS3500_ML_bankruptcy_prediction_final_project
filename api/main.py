import logging
import math
from datetime import date
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from api import companies_db, history_db, model_eval
from api.schemas import (
    CompanyDetail,
    CompanyListResponse,
    CompanyRatios,
    HistoryResponse,
    PredictionResult,
    WhatIfRequest,
    WhatIfResponse,
    ratio_cols,
)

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


# Feature 4 (Joshua): company lookup and what-if simulator
COMPANY_DATA_MISSING = "company data not found, run prepare_data.py first"


def score(rows):
    """Score a list of ratio dicts with the model. Unlike /predict, nothing is saved to history."""
    if model is None:
        raise HTTPException(status_code=503, detail="model not found, run train_model.py first")
    probabilities = model.predict_proba(pd.DataFrame(rows)[ratio_cols])[:, 1]
    return [{"probability": round(float(p), 4), "risk_level": risk_level(float(p))} for p in probabilities]


def load_company(company_name):
    """Every year of one company's data, oldest first. 404 if the company is unknown."""
    try:
        years = companies_db.get_company(company_name)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail=COMPANY_DATA_MISSING)
    if not years:
        raise HTTPException(status_code=404, detail=f"company '{company_name}' not found")
    return years


@app.get("/companies", response_model=CompanyListResponse)
def list_companies(
    search: Optional[str] = Query(None, max_length=50),
    bankrupt_only: bool = False,
    limit: int = Query(50, ge=1, le=500),
):
    search = search.strip() if search else None
    try:
        rows = companies_db.search_companies(search, bankrupt_only, limit)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail=COMPANY_DATA_MISSING)
    return {"count": len(rows), "companies": rows}


@app.get("/companies/{company_name}", response_model=CompanyDetail)
def company_detail(company_name: str):
    years = load_company(company_name)
    scores = score(years)
    return {
        "company_name": company_name,
        "went_bankrupt": any(y["bankrupt_next_year"] for y in years),
        "years": [{**y, **s} for y, s in zip(years, scores)],
    }


def check_changes(changes):
    """422 if a change names an unknown ratio or is not a finite number (NaN / Infinity)."""
    unknown = sorted(set(changes) - set(ratio_cols))
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"unknown ratio(s) in changes: {', '.join(unknown)}. Allowed: {', '.join(ratio_cols)}",
        )
    not_finite = sorted(name for name, value in changes.items() if not math.isfinite(value))
    if not_finite:
        raise HTTPException(status_code=422, detail=f"changes must be finite numbers: {', '.join(not_finite)}")


@app.post("/companies/{company_name}/whatif", response_model=WhatIfResponse)
def what_if(company_name: str, request: WhatIfRequest):
    check_changes(request.changes)
    years = load_company(company_name)
    base = next((y for y in years if y["year"] == request.year), None)
    if base is None:
        available = ", ".join(str(y["year"]) for y in years)
        raise HTTPException(
            status_code=404,
            detail=f"{company_name} has no data for {request.year} (available years: {available})",
        )

    original_ratios = {col: base[col] for col in ratio_cols}
    try:
        # re-validate the changed ratios with the same rules as /predict (e.g. current ratio >= 0)
        adjusted_ratios = CompanyRatios(**{**original_ratios, **request.changes}).model_dump()
    except ValidationError as e:
        # report each error at its place in the request body, like FastAPI's own 422s
        raise RequestValidationError(
            [{**err, "loc": ("body", "changes", *err["loc"])} for err in e.errors()]
        )

    original, adjusted = score([original_ratios, adjusted_ratios])
    return {
        "company_name": company_name,
        "year": request.year,
        "original_ratios": original_ratios,
        "adjusted_ratios": adjusted_ratios,
        "original": original,
        "adjusted": adjusted,
        "change": round(adjusted["probability"] - original["probability"], 4),
    }
