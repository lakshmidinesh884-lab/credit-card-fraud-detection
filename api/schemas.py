"""Pydantic schemas for the FastAPI fraud detection service."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    """Input transaction payload matching Kaggle creditcard.csv features."""

    Time: float = Field(..., ge=0.0, description="Seconds elapsed since first transaction.")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0.0, description="Transaction amount in USD.")

    # Optional metadata used by the streaming simulator & dashboard (never fed to the model)
    transaction_id: Optional[str] = Field(
        default=None, description="Optional client-supplied transaction identifier."
    )
    true_label: Optional[int] = Field(
        default=None, ge=0, le=1, description="Optional ground-truth label for demo telemetry."
    )


class PredictionResponse(BaseModel):
    """Response returned by POST /predict."""

    transaction_id: str
    timestamp: str
    amount: float
    fraud_probability: float
    label: Literal["Fraud", "Safe"]
    is_fraud: bool
    risk_level: Literal["Low", "Medium", "High", "Critical"]
    threshold: float
    model_name: str
    latency_ms: float
    true_label: Optional[int] = None


class HealthResponse(BaseModel):
    """Response returned by GET /health."""

    status: str
    model_loaded: bool
    model_name: str
    threshold: float
    transactions_scored: int
    uptime_seconds: float
