"""Realistic synthetic generator matching Kaggle's creditcard.csv schema.

If the real Kaggle Credit Card Fraud Detection dataset (creditcard.csv) is not
placed in `data/`, this module generates a realistic imbalanced dataset with:
  - 30 numeric input features: Time, V1..V28 (PCA-like components), Amount
  - Binary target: Class (0 = Safe, 1 = Fraud) at ~0.2% fraud prevalence
  - Bimodal diurnal transaction time over 48 hours (0 to 172,792 seconds)
  - Right-skewed log-normal legitimate amounts and bimodal fraud amounts
    (small card-testing charges + larger fraudulent purchases)
  - Non-linear feature interactions plus realistic overlap between classes
    (stealthy fraud & rare legitimate outliers) so models face a genuine
    precision-recall trade-off rather than trivial 1.000 separability.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATASET_PATH,
    DEFAULT_SYNTHETIC_FRAUD_RATE,
    DEFAULT_SYNTHETIC_ROWS,
    FEATURE_COLUMNS,
    PCA_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    ensure_directories,
)

# Approximate standard deviations of V1..V28 inspired by the ULB PCA dataset
_PCA_STDS = np.array([
    1.96, 1.65, 1.52, 1.42, 1.38, 1.33, 1.24, 1.19, 1.10, 1.09,
    1.02, 1.00, 1.00, 0.96, 0.92, 0.88, 0.85, 0.84, 0.81, 0.77,
    0.73, 0.73, 0.62, 0.61, 0.52, 0.48, 0.40, 0.33,
])

# Key PCA components that carry fraud signal (matching ULB empirical patterns)
_FRAUD_SHIFT = {
    "V1": -2.4,
    "V2": 2.0,
    "V3": -3.1,
    "V4": 2.7,
    "V5": -1.4,
    "V7": -2.5,
    "V9": -1.6,
    "V10": -2.9,
    "V11": 2.4,
    "V12": -3.2,
    "V14": -3.6,
    "V16": -2.2,
    "V17": -3.1,
    "V18": -1.4,
}


def _sample_diurnal_time(rng: np.random.Generator, n: int, is_fraud: bool) -> np.ndarray:
    """Sample transaction timestamps across 48 hours (in seconds).

    Legitimate activity dips sharply during late-night hours, whereas fraud
    occurs slightly more uniformly across the 24-hour cycle.
    """
    day = rng.integers(0, 2, size=n)
    if is_fraud:
        # Fraud slightly skewed toward late-night / early-morning hours
        mix = rng.random(n) < 0.35
        hour = np.where(
            mix,
            rng.normal(3.5, 2.5, size=n) % 24.0,
            rng.uniform(0.0, 24.0, size=n),
        )
    else:
        # Legitimate transactions peak during afternoon (13:00) and evening (20:00)
        comp = rng.choice([0, 1, 2], size=n, p=[0.48, 0.42, 0.10])
        hour = np.where(
            comp == 0,
            rng.normal(13.0, 3.2, size=n),
            np.where(
                comp == 1,
                rng.normal(19.5, 2.8, size=n),
                rng.uniform(0.0, 24.0, size=n),
            ),
        ) % 24.0
    seconds = day * 86_400.0 + hour * 3_600.0
    return np.clip(seconds, 0.0, 172_792.0)


def _sample_amounts(rng: np.random.Generator, n: int, is_fraud: bool) -> np.ndarray:
    """Sample realistic transaction amounts in USD."""
    if not is_fraud:
        raw = rng.lognormal(mean=3.55, sigma=1.35, size=n)
        return np.round(np.clip(raw, 0.01, 25_691.16), 2)

    # Fraud exhibits card-testing micro-charges + high-value cash-outs
    mode = rng.choice([0, 1, 2], size=n, p=[0.38, 0.40, 0.22])
    micro = rng.lognormal(mean=1.4, sigma=0.8, size=n)
    mid = rng.lognormal(mean=4.6, sigma=0.9, size=n)
    large = rng.lognormal(mean=6.3, sigma=0.7, size=n)
    raw = np.where(mode == 0, micro, np.where(mode == 1, mid, large))
    return np.round(np.clip(raw, 0.01, 2_500.00), 2)


def generate_synthetic_dataset(
    n_samples: int = DEFAULT_SYNTHETIC_ROWS,
    fraud_rate: float = DEFAULT_SYNTHETIC_FRAUD_RATE,
    output_path: Path = DATASET_PATH,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate and persist a realistic synthetic credit card fraud dataset.

    Parameters
    ----------
    n_samples : int
        Total number of transactions (default 100,000).
    fraud_rate : float
        Fraction of fraudulent transactions (default 0.002 ≈ 0.2%).
    output_path : Path
        Destination CSV path.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Generated dataset sorted chronologically by Time.
    """
    ensure_directories()
    rng = np.random.default_rng(seed)

    n_fraud = max(20, int(round(n_samples * fraud_rate)))
    n_legit = n_samples - n_fraud

    # --- 1. Legitimate transactions ---
    v_legit = rng.normal(loc=0.0, scale=_PCA_STDS, size=(n_legit, len(PCA_FEATURES)))

    # Inject mild heavy-tail noise (rare legitimate anomalies) to create realistic FPs
    n_hard_legit = max(10, int(0.0007 * n_legit))
    hard_legit_idx = rng.choice(n_legit, size=n_hard_legit, replace=False)
    for feat, shift in _FRAUD_SHIFT.items():
        col_i = PCA_FEATURES.index(feat)
        scale_factor = rng.uniform(0.35, 0.90, size=n_hard_legit)
        v_legit[hard_legit_idx, col_i] += shift * scale_factor

    t_legit = _sample_diurnal_time(rng, n_legit, is_fraud=False)
    a_legit = _sample_amounts(rng, n_legit, is_fraud=False)

    legit_df = pd.DataFrame(v_legit, columns=PCA_FEATURES)
    legit_df.insert(0, "Time", np.round(t_legit, 0))
    legit_df["Amount"] = a_legit
    legit_df[TARGET_COLUMN] = 0

    # --- 2. Fraudulent transactions (two distinct archetypes + stealthy cases) ---
    v_fraud = rng.normal(loc=0.0, scale=_PCA_STDS * 1.15, size=(n_fraud, len(PCA_FEATURES)))

    # Archetype A (~55%): strong classic fraud cluster with partial noise
    # Archetype B (~27%): non-linear interaction fraud (moderate shifts, flipped V4/V11)
    # Archetype C (~18%): stealthy fraud closely resembling legitimate transactions
    archetype = rng.choice([0, 1, 2], size=n_fraud, p=[0.55, 0.27, 0.18])
    for feat, shift in _FRAUD_SHIFT.items():
        col_i = PCA_FEATURES.index(feat)
        strength = np.where(
            archetype == 0,
            rng.uniform(0.75, 1.35, size=n_fraud),
            np.where(
                archetype == 1,
                rng.uniform(0.35, 0.85, size=n_fraud),
                rng.uniform(0.05, 0.35, size=n_fraud),
            ),
        )
        v_fraud[:, col_i] += shift * strength

    # Add non-linear signature for archetype B so tree-based models shine
    idx_b = archetype == 1
    v_fraud[idx_b, PCA_FEATURES.index("V14")] -= 0.9 * np.abs(
        v_fraud[idx_b, PCA_FEATURES.index("V10")]
    )
    v_fraud[idx_b, PCA_FEATURES.index("V12")] -= 0.6 * (
        v_fraud[idx_b, PCA_FEATURES.index("V11")] > 0
    ).astype(float)

    t_fraud = _sample_diurnal_time(rng, n_fraud, is_fraud=True)
    a_fraud = _sample_amounts(rng, n_fraud, is_fraud=True)

    fraud_df = pd.DataFrame(v_fraud, columns=PCA_FEATURES)
    fraud_df.insert(0, "Time", np.round(t_fraud, 0))
    fraud_df["Amount"] = a_fraud
    fraud_df[TARGET_COLUMN] = 1

    # --- 3. Combine, round, sort chronologically ---
    df = pd.concat([legit_df, fraud_df], ignore_index=True)
    df[PCA_FEATURES] = df[PCA_FEATURES].round(6)
    df = df[[*FEATURE_COLUMNS, TARGET_COLUMN]].sort_values("Time").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    actual_rate = df[TARGET_COLUMN].mean() * 100
    print(
        f"[data_generator] Saved synthetic dataset to {output_path}\n"
        f"  Rows: {len(df):,} | Fraud: {int(df[TARGET_COLUMN].sum()):,} ({actual_rate:.3f}%) | "
        f"Safe: {int((df[TARGET_COLUMN] == 0).sum()):,}"
    )
    return df


def load_or_create_dataset(
    dataset_path: Path = DATASET_PATH,
    n_samples: int = DEFAULT_SYNTHETIC_ROWS,
    fraud_rate: float = DEFAULT_SYNTHETIC_FRAUD_RATE,
) -> pd.DataFrame:
    """Load `creditcard.csv` if present; otherwise generate synthetic data."""
    if dataset_path.exists():
        df = pd.read_csv(dataset_path)
        print(
            f"[data_generator] Loaded existing dataset from {dataset_path} "
            f"({len(df):,} rows, {int(df[TARGET_COLUMN].sum()):,} fraud)."
        )
        return df

    print(
        f"[data_generator] {dataset_path.name} not found. "
        "Generating realistic synthetic imbalanced dataset (~0.2% fraud)..."
    )
    return generate_synthetic_dataset(
        n_samples=n_samples,
        fraud_rate=fraud_rate,
        output_path=dataset_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic creditcard.csv dataset.")
    parser.add_argument("--n-samples", type=int, default=DEFAULT_SYNTHETIC_ROWS)
    parser.add_argument("--fraud-rate", type=float, default=DEFAULT_SYNTHETIC_FRAUD_RATE)
    parser.add_argument("--output", type=Path, default=DATASET_PATH)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    generate_synthetic_dataset(
        n_samples=args.n_samples,
        fraud_rate=args.fraud_rate,
        output_path=args.output,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
