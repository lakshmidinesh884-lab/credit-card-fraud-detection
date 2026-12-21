"""FastAPI real-time Credit Card Fraud Detection API.

Endpoints:
  - GET  /health        : Service health, loaded model info, uptime
  - POST /predict       : Score a single transaction -> fraud probability + label
  - GET  /transactions  : Recent scored transactions for live dashboard
  - GET  /metrics       : Real-time KPI summary (total, fraud count, rate, money saved)
  - GET  /model-info    : Saved training metadata & model comparison table
  - POST /reset         : Clear live transaction stream buffer & log file
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import HealthResponse, PredictionResponse, TransactionRequest
from src.config import (
    BEST_MODEL_PATH,
    DEFAULT_DECISION_THRESHOLD,
    FEATURE_COLUMNS,
    LIVE_LOG_PATH,
    MAX_LIVE_TRANSACTIONS_BUFFER,
    MODEL_METADATA_PATH,
    ensure_directories,
)

# Shared in-memory runtime state guarded by a lock for thread safety
_state_lock = threading.Lock()
_start_time = time.time()
_model: Any = None
_metadata: dict[str, Any] = {}
_transactions: deque[dict[str, Any]] = deque(maxlen=MAX_LIVE_TRANSACTIONS_BUFFER)
_total_scored = 0
_total_fraud = 0
_total_money_saved = 0.0


def _classify_risk(probability: float, threshold: float) -> str:
    """Map fraud probability to a human-readable risk tier."""
    if probability >= max(0.85, threshold):
        return "Critical"
    if probability >= threshold:
        return "High"
    if probability >= threshold * 0.5:
        return "Medium"
    return "Low"


def _load_model_and_history() -> None:
    """Load persisted model pipeline, metadata, and any existing live log."""
    global _model, _metadata, _total_scored, _total_fraud, _total_money_saved
    ensure_directories()

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {BEST_MODEL_PATH}. Run `python -m src.train` first."
        )

    _model = joblib.load(BEST_MODEL_PATH)

    if MODEL_METADATA_PATH.exists():
        _metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    else:
        _metadata = {
            "best_model": type(_model.named_steps.get("classifier", _model)).__name__,
            "decision_threshold": DEFAULT_DECISION_THRESHOLD,
        }

    # Restore recent transactions from disk so dashboard survives API restarts
    if LIVE_LOG_PATH.exists():
        with _state_lock:
            _transactions.clear()
            _total_scored = 0
            _total_fraud = 0
            _total_money_saved = 0.0
            for line in LIVE_LOG_PATH.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    _transactions.append(rec)
                    _total_scored += 1
                    if rec.get("is_fraud"):
                        _total_fraud += 1
                        _total_money_saved += float(rec.get("amount", 0.0))
                except json.JSONDecodeError:
                    continue


def _append_live_record(record: dict[str, Any]) -> None:
    """Append scored transaction to in-memory ring buffer and JSONL log."""
    global _total_scored, _total_fraud, _total_money_saved
    with _state_lock:
        _transactions.append(record)
        _total_scored += 1
        if record["is_fraud"]:
            _total_fraud += 1
            _total_money_saved += float(record["amount"])
        with LIVE_LOG_PATH.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record) + "\n")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the ML model once at startup."""
    _load_model_and_history()
    yield


app = FastAPI(
    title="Real-Time Credit Card Fraud Detection API",
    description="Scores credit card transactions in real time using a SMOTE-balanced ML pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS so local dashboards or web frontends can query the API freely
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["General"])
def root() -> dict[str, str]:
    """Basic welcome response pointing to interactive OpenAPI docs."""
    return {
        "service": "Credit Card Fraud Detection API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
def health_check() -> HealthResponse:
    """Return service health status, loaded model name, and runtime counters."""
    return HealthResponse(
        status="healthy" if _model is not None else "degraded",
        model_loaded=_model is not None,
        model_name=str(_metadata.get("best_model", "unloaded")),
        threshold=float(_metadata.get("decision_threshold", DEFAULT_DECISION_THRESHOLD)),
        transactions_scored=_total_scored,
        uptime_seconds=round(time.time() - _start_time, 2),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_transaction(tx: TransactionRequest) -> PredictionResponse:
    """Predict fraud probability and class label (`Fraud` / `Safe`) for one transaction."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    t0 = time.perf_counter()
    row_dict = tx.model_dump()
    features_df = pd.DataFrame([{col: row_dict[col] for col in FEATURE_COLUMNS}], columns=FEATURE_COLUMNS)

    fraud_prob = float(_model.predict_proba(features_df)[0, 1])
    threshold = float(_metadata.get("decision_threshold", DEFAULT_DECISION_THRESHOLD))
    is_fraud = fraud_prob >= threshold
    label = "Fraud" if is_fraud else "Safe"
    latency_ms = (time.perf_counter() - t0) * 1000.0

    record = {
        "transaction_id": tx.transaction_id or f"TX-{uuid.uuid4().hex[:8].upper()}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "amount": round(float(tx.Amount), 2),
        "fraud_probability": round(fraud_prob, 6),
        "label": label,
        "is_fraud": is_fraud,
        "risk_level": _classify_risk(fraud_prob, threshold),
        "threshold": threshold,
        "model_name": str(_metadata.get("best_model", "unknown")),
        "latency_ms": round(latency_ms, 2),
        "true_label": tx.true_label,
    }
    _append_live_record(record)
    return PredictionResponse(**record)


@app.get("/transactions", tags=["Monitoring"])
def get_recent_transactions(
    limit: int = Query(default=200, ge=1, le=MAX_LIVE_TRANSACTIONS_BUFFER),
) -> dict[str, Any]:
    """Return the most recent scored transactions (newest last for easy charting)."""
    with _state_lock:
        items = list(_transactions)[-limit:]
    return {"count": len(items), "total_scored": _total_scored, "transactions": items}


@app.get("/metrics", tags=["Monitoring"])
def get_live_metrics() -> dict[str, Any]:
    """Return live KPI aggregates computed over all scored transactions."""
    with _state_lock:
        recent = list(_transactions)
        total = _total_scored
        fraud = _total_fraud
        saved = _total_money_saved

    fraud_rate_pct = (fraud / total * 100.0) if total > 0 else 0.0
    avg_prob = (
        sum(r["fraud_probability"] for r in recent) / len(recent) if recent else 0.0
    )
    avg_latency = (
        sum(r["latency_ms"] for r in recent) / len(recent) if recent else 0.0
    )
    latest_fraud = next((r for r in reversed(recent) if r.get("is_fraud")), None)

    return {
        "total_transactions": total,
        "fraud_count": fraud,
        "safe_count": max(total - fraud, 0),
        "fraud_rate_pct": round(fraud_rate_pct, 2),
        "money_saved": round(saved, 2),
        "avg_fraud_probability": round(avg_prob, 4),
        "avg_latency_ms": round(avg_latency, 2),
        "latest_fraud": latest_fraud,
        "model_name": str(_metadata.get("best_model", "unknown")),
        "threshold": float(_metadata.get("decision_threshold", DEFAULT_DECISION_THRESHOLD)),
    }


@app.get("/model-info", tags=["General"])
def get_model_info() -> dict[str, Any]:
    """Return model training metadata and comparison metrics."""
    if not _metadata:
        raise HTTPException(status_code=404, detail="Model metadata not found.")
    return _metadata


@app.post("/reset", tags=["Monitoring"])
def reset_live_stream() -> dict[str, str]:
    """Clear the live transaction history buffer and log file."""
    global _total_scored, _total_fraud, _total_money_saved
    with _state_lock:
        _transactions.clear()
        _total_scored = 0
        _total_fraud = 0
        _total_money_saved = 0.0
        if LIVE_LOG_PATH.exists():
            LIVE_LOG_PATH.write_text("", encoding="utf-8")
    return {"status": "reset", "message": "Live transaction stream cleared."}
