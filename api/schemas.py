from typing import Dict, List
from pydantic import BaseModel, ConfigDict, Field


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


# Feature 4 (Joshua): company lookup and what-if simulator

class CompanySummary(BaseModel):
    """One company in the search results."""
    company_name: str
    first_year: int
    last_year: int
    num_years: int
    went_bankrupt: bool


class CompanyListResponse(BaseModel):
    count: int
    companies: List[CompanySummary]


class CompanyYear(CompanyRatios):
    """One year of a company's data: its 9 ratios, what happened, and the model's score."""
    year: int
    bankrupt_next_year: bool
    probability: float
    risk_level: str


class CompanyDetail(BaseModel):
    company_name: str
    went_bankrupt: bool
    years: List[CompanyYear]


class WhatIfRequest(BaseModel):
    """Which year of the company to start from, and the ratios to change (any subset of the 9)."""
    model_config = ConfigDict(extra="forbid")

    year: int
    # Ratio names and finite values are checked in the endpoint, not here: a validation error
    # here would echo a NaN back in the 422 response, which FastAPI cannot encode as JSON.
    changes: Dict[str, float] = Field(default_factory=dict)


class WhatIfResponse(BaseModel):
    company_name: str
    year: int
    original_ratios: CompanyRatios
    adjusted_ratios: CompanyRatios
    original: PredictionResult
    adjusted: PredictionResult
    change: float  # adjusted probability minus original probability
