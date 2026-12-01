"""Pydantic models = input validation and response shapes."""
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

LoanPurpose = Literal["debt_consolidation", "credit_card", "home_improvement", "car",
                      "major_purchase", "medical", "small_business", "other"]
HomeOwnership = Literal["RENT", "MORTGAGE", "OWN", "OTHER"]


class ApplicantInput(BaseModel):
    applicant_name: Optional[str] = Field(None, max_length=100, description="Optional label for the report")
    age: int = Field(..., ge=18, le=100)
    annual_income: float = Field(..., gt=0, le=50_000_000)
    employment_length: float = Field(..., ge=0, le=60, description="Years")
    loan_amount: float = Field(..., gt=0, le=50_000_000)
    loan_term: int = Field(..., ge=6, le=360, description="Months")
    interest_rate: float = Field(..., ge=0, le=60, description="Percent per year")
    debt_to_income: float = Field(..., ge=0, le=300, description="Percent")
    credit_score: int = Field(..., ge=300, le=850)
    num_existing_loans: int = Field(..., ge=0, le=50)
    num_credit_inquiries: int = Field(..., ge=0, le=50)
    previous_delinquencies: int = Field(..., ge=0, le=50)
    revolving_utilization: float = Field(..., ge=0, le=200, description="Percent")
    monthly_debt_payments: float = Field(..., ge=0, le=5_000_000)
    loan_purpose: LoanPurpose
    home_ownership: HomeOwnership

    model_config = ConfigDict(json_schema_extra={"example": {
        "applicant_name": "Demo Applicant", "age": 34, "annual_income": 65000, "employment_length": 6,
        "loan_amount": 15000, "loan_term": 36, "interest_rate": 11.5, "debt_to_income": 32,
        "credit_score": 690, "num_existing_loans": 2, "num_credit_inquiries": 1,
        "previous_delinquencies": 0, "revolving_utilization": 38, "monthly_debt_payments": 1100,
        "loan_purpose": "debt_consolidation", "home_ownership": "RENT"}})


class Factor(BaseModel):
    feature: str
    label: str
    value: str
    effect_points: float
    direction: str
    text: str


class PredictionResult(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    application_id: int
    created_at: datetime
    applicant_name: Optional[str]
    default_probability: float
    repayment_probability: float
    risk_score: int
    risk_category: str
    top_factors: List[Factor]
    report: str
    model_name: str
    inputs: Dict[str, Any]
    disclaimer: str


class BatchRequest(BaseModel):
    applicants: List[ApplicantInput] = Field(..., min_length=1, max_length=500)


class BatchResponse(BaseModel):
    count: int
    summary: Dict[str, int]
    results: List[PredictionResult]
