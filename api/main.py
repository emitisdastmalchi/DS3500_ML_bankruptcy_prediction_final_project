from fastapi import FastAPI
from api.schemas import CompanyRatios, PredictionResult

app = FastAPI(title="Bankruptcy Prediction API")

def risk_level(p: float) -> str:
    if p >= 0.6:
        return "high"
    if p >= 0.3:
        return "medium"
    return "low"

@app.post("/predict", response_model=PredictionResult)
def predict(ratios: CompanyRatios):
    # placeholder: replace with the real model once trained
    probability = 0.5
    return {"probability": probability, "risk_level": risk_level(probability)}