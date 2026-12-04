from typing import List
from pydantic import BaseModel, Field


class CompanyRatios(BaseModel):
    debt_to_equity: float                         # negative = negative equity, allowed
    liabilities_to_assets: float = Field(ge=0)
    current_ratio: float = Field(ge=0)
    working_capital_to_assets: float
    roa: float
    ebit_to_assets: float
    retained_earnings_to_assets: float
    market_value_to_liabilities: float = Field(ge=0)
    sales_to_assets: float = Field(ge=0)


class PredictionResult(BaseModel):
    probability: float
    risk_level: str


ratio_cols = list(CompanyRatios.model_fields)

class HistoryRecord(CompanyRatios):
    """One saved prediction: the 9 input ratios plus its result."""
    id: int
    created_at: str
    probability: float
    risk_level: str


class HistoryResponse(BaseModel):
    count: int
    predictions: List[HistoryRecord]