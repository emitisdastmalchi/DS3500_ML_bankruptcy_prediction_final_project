from pydantic import BaseModel, Field

class CompanyRatios(BaseModel):
    debt_to_equity: float                       # can be negative (negative equity)
    current_ratio: float = Field(ge=0)
    roa: float = Field(ge=-10, le=10)
    interest_coverage: float

class PredictionResult(BaseModel):
    probability: float
    risk_level: str