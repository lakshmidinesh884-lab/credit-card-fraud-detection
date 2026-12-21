"""Real-time transaction streaming simulator.

Continuously draws transactions from `data/creditcard.csv`, injects a
configurable fraud rate (default ~2% so fraud alerts appear regularly during
live demos), applies tiny numeric jitter so rows look unique, and POSTs each
transaction to the FastAPI `/predict` endpoint every second.

Usage:
    python -m src.simulator
    python -m src.simulator --api-url http://127.0.0.1:8000 --interval 1.0 --fraud-rate 0.02
    python -m src.simulator --count 25 --interval 0.2
"""

from __future__ import annotations

import argparse
import time
import uuid

import numpy as np
import pandas as pd
import requests

from src.config import (
    DATASET_PATH,
    DEFAULT_API_URL,
    DEFAULT_SIMULATOR_FRAUD_RATE,
    DEFAULT_SIMULATOR_INTERVAL,
    FEATURE_COLUMNS,
    PCA_FEATURES,
    TARGET_COLUMN,
)
from src.data_generator import load_or_create_dataset


def wait_for_api(api_url: str, timeout_sec: float = 30.0) -> bool:
    """Wait until the FastAPI `/health` endpoint responds with HTTP 200."""
    health_url = f"{api_url.rstrip('/')}/health"
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            resp = requests.get(health_url, timeout=3)
            if resp.status_code == 200:
                info = resp.json()
                print(
                    f"[simulator] Connected to API ({info.get('model_name', 'unknown')} | "
                    f"threshold={info.get('threshold', 0.5)})"
                )
                return True
        except requests.RequestException:
            pass
        time.sleep(1.0)
    return False


def build_transaction_payload(
    safe_pool: pd.DataFrame,
    fraud_pool: pd.DataFrame,
    rng: np.random.Generator,
    fraud_rate: float,
    tx_index: int,
) -> dict:
    """Sample one transaction (with ~fraud_rate chance of injecting fraud)."""
    inject_fraud = rng.random() < fraud_rate
    pool = fraud_pool if inject_fraud else safe_pool
    row = pool.iloc[int(rng.integers(0, len(pool)))]

    payload: dict[str, float | int | str] = {
        "transaction_id": f"TX-{tx_index:05d}-{uuid.uuid4().hex[:6].upper()}",
        "true_label": int(row[TARGET_COLUMN]),
        "Time": float(np.clip(row["Time"] + rng.normal(0, 60.0), 0.0, 172_792.0)),
        "Amount": float(round(max(0.50, float(row["Amount"]) * rng.uniform(0.92, 1.08)), 2)),
    }
    for col in PCA_FEATURES:
        # Subtle jitter keeps streamed transactions realistic without destroying fraud signature
        payload[col] = float(round(float(row[col]) + rng.normal(0, 0.04), 6))

    return payload


def run_simulator(
    api_url: str = DEFAULT_API_URL,
    interval: float = DEFAULT_SIMULATOR_INTERVAL,
    fraud_rate: float = DEFAULT_SIMULATOR_FRAUD_RATE,
    count: int | None = None,
    seed: int | None = None,
) -> None:
    """Stream transactions continuously to the prediction API."""
    df = load_or_create_dataset(DATASET_PATH)
    safe_pool = df[df[TARGET_COLUMN] == 0][[*FEATURE_COLUMNS, TARGET_COLUMN]].reset_index(drop=True)
    fraud_pool = df[df[TARGET_COLUMN] == 1][[*FEATURE_COLUMNS, TARGET_COLUMN]].reset_index(drop=True)
    rng = np.random.default_rng(seed)

    if not wait_for_api(api_url, timeout_sec=20.0):
        raise RuntimeError(
            f"API not reachable at {api_url}/health. Start FastAPI first with:\n"
            "  uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload"
        )

    predict_url = f"{api_url.rstrip('/')}/predict"
    sent = 0
    flagged = 0
    true_frauds = 0

    print(
        f"[simulator] Streaming to {predict_url} every {interval:.2f}s "
        f"(injected fraud rate: {fraud_rate * 100:.1f}%). Press Ctrl+C to stop.\n"
    )

    try:
        while count is None or sent < count:
            sent += 1
            payload = build_transaction_payload(safe_pool, fraud_pool, rng, fraud_rate, sent)
            if payload["true_label"] == 1:
                true_frauds += 1

            try:
                resp = requests.post(predict_url, json=payload, timeout=5)
                resp.raise_for_status()
                res = resp.json()
                is_fraud = res["label"] == "Fraud"
                if is_fraud:
                    flagged += 1
                tag = "[FRAUD ALERT]" if is_fraud else "[SAFE]       "
                print(
                    f"{tag} {res['transaction_id']} | "
                    f"Amount=${res['amount']:8.2f} | "
                    f"Prob={res['fraud_probability']:.4f} | "
                    f"Risk={res['risk_level']:<6} | "
                    f"True={payload['true_label']} | "
                    f"{res['latency_ms']:.2f}ms"
                )
            except requests.RequestException as exc:
                print(f"[simulator] Request error for tx #{sent}: {exc}")

            if count is None or sent < count:
                time.sleep(interval)
    except KeyboardInterrupt:
        print("\n[simulator] Stopped by user.")
    finally:
        print(
            f"\n[simulator] Summary: sent={sent}, injected_fraud={true_frauds}, "
            f"flagged_by_model={flagged}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time credit card transaction simulator.")
    parser.add_argument("--api-url", type=str, default=DEFAULT_API_URL)
    parser.add_argument("--interval", type=float, default=DEFAULT_SIMULATOR_INTERVAL)
    parser.add_argument("--fraud-rate", type=float, default=DEFAULT_SIMULATOR_FRAUD_RATE)
    parser.add_argument("--count", type=int, default=None, help="Stop after N transactions.")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    run_simulator(
        api_url=args.api_url,
        interval=args.interval,
        fraud_rate=args.fraud_rate,
        count=args.count,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
