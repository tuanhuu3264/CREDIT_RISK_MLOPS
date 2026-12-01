"""Request / response models. These drive validation AND the Swagger docs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EXAMPLE_APPLICANT = {
    "checking_status": "<0",
    "duration": 24,
    "credit_history": "existing paid",
    "purpose": "radio/tv",
    "credit_amount": 3500,
    "savings_status": "<100",
    "employment": "1<=X<4",
    "installment_commitment": 3,
    "personal_status": "male single",
    "other_parties": "none",
    "residence_since": 2,
    "property_magnitude": "car",
    "age": 32,
    "other_payment_plans": "none",
    "housing": "own",
    "existing_credits": 1,
    "job": "skilled",
    "num_dependents": 1,
    "own_telephone": "none",
    "foreign_worker": "yes",
}


class Applicant(BaseModel):
    """A loan application (German Credit schema)."""

    model_config = ConfigDict(json_schema_extra={"example": EXAMPLE_APPLICANT})

    checking_status: Literal["<0", "0<=X<200", ">=200", "no checking"]
    duration: int = Field(..., ge=1, le=120, description="Loan duration in months")
    credit_history: Literal[
        "no credits/all paid", "all paid", "existing paid", "delayed previously", "critical/other existing credit"
    ]
    purpose: Literal[
        "new car",
        "used car",
        "furniture/equipment",
        "radio/tv",
        "domestic appliance",
        "repairs",
        "education",
        "vacation",
        "retraining",
        "business",
        "other",
    ]
    credit_amount: float = Field(..., gt=0, le=100_000, description="Requested amount (DM)")
    savings_status: Literal["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"]
    employment: Literal["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"]
    installment_commitment: int = Field(..., ge=1, le=4, description="Installment rate, % of income (1-4)")
    personal_status: (
        Literal["male div/sep", "female div/dep/mar", "male single", "male mar/wid", "female single"] | None
    ) = Field(None, description="Audit only - NOT used by the model")
    other_parties: Literal["none", "co applicant", "guarantor"]
    residence_since: int = Field(..., ge=1, le=4)
    property_magnitude: Literal["real estate", "life insurance", "car", "no known property"]
    age: int = Field(..., ge=18, le=100)
    other_payment_plans: Literal["bank", "stores", "none"]
    housing: Literal["rent", "own", "for free"]
    existing_credits: int = Field(..., ge=1, le=10)
    job: Literal["unemp/unskilled non res", "unskilled resident", "skilled", "high qualif/self emp/mgmt"]
    num_dependents: int = Field(..., ge=0, le=10)
    own_telephone: Literal["none", "yes"]
    foreign_worker: Literal["yes", "no"] | None = Field(None, description="Audit only - NOT used by the model")


class PredictionResponse(BaseModel):
    default_probability: float = Field(..., description="Estimated probability the applicant defaults")
    decision: Literal["approve", "reject"]
    risk_level: Literal["low", "medium", "high"]
    threshold: float
    model_version: str


class BatchRequest(BaseModel):
    applicants: list[Applicant] = Field(..., min_length=1, max_length=100)


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]


class Reason(BaseModel):
    feature: str
    value: float | int | str
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]


class ExplanationResponse(PredictionResponse):
    top_reasons: list[Reason]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None
