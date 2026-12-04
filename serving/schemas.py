"""Pydantic input/output schemas - malformed payloads are rejected with HTTP 422
before they ever reach the model."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
InternetDep = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unknown fields -> 422

    gender: Literal["Male", "Female"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="months with the company")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetDep
    OnlineBackup: InternetDep
    DeviceProtection: InternetDep
    TechSupport: InternetDep
    StreamingTV: InternetDep
    StreamingMovies: InternetDep
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    # free-text on purpose: new payment methods appear over time; the encoder
    # handles unseen categories (handle_unknown="ignore") instead of failing
    PaymentMethod: str = Field(min_length=1, max_length=60)
    MonthlyCharges: float = Field(ge=0, le=10_000)
    # optional: blank for brand-new customers; imputed by the fitted pipeline
    TotalCharges: Optional[float] = Field(default=None, ge=0)


class PredictRequest(BaseModel):
    customers: List[Customer] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    churn_probability: float
    churn: bool
    fallback: bool = False


class PredictResponse(BaseModel):
    model_version: str
    threshold: float
    predictions: List[Prediction]
    latency_ms: float
