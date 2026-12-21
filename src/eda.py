"""Data cleaning and Exploratory Data Analysis (EDA) pipeline.

Loads `data/creditcard.csv` (or generates a realistic synthetic fallback if
missing), audits data quality (missing values, duplicates, invalid rows), prints
class imbalance diagnostics, and saves publication-quality plots to
`models/plots/` plus a JSON summary to `data/eda_summary.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless plot generation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    DATASET_PATH,
    EDA_SUMMARY_PATH,
    FEATURE_COLUMNS,
    PCA_FEATURES,
    PLOTS_DIR,
    TARGET_COLUMN,
    ensure_directories,
)
from src.data_generator import load_or_create_dataset

# Consistent visual theme for portfolio plots
SAFE_COLOR = "#10B981"   # Emerald green
FRAUD_COLOR = "#EF4444"  # Alert red
ACCENT_COLOR = "#3B82F6" # Slate blue

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate schema, inspect nulls/duplicates, and return cleaned DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Raw transaction dataset.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        Cleaned dataset and audit report dictionary.
    """
    expected_cols = [*FEATURE_COLUMNS, TARGET_COLUMN]
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    df = df[expected_cols].copy()
    initial_rows = len(df)
    missing_total = int(df.isna().sum().sum())
    missing_by_col = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
    duplicate_rows = int(df.duplicated().sum())
    negative_amounts = int((df["Amount"] < 0).sum())

    # Drop rows without target labels; impute numeric feature nulls with median
    if df[TARGET_COLUMN].isna().any():
        df = df.dropna(subset=[TARGET_COLUMN])

    for col in FEATURE_COLUMNS:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Remove exact duplicates and invalid negative amounts
    if duplicate_rows > 0:
        df = df.drop_duplicates().reset_index(drop=True)
    if negative_amounts > 0:
        df = df[df["Amount"] >= 0].reset_index(drop=True)

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    audit = {
        "initial_rows": initial_rows,
        "cleaned_rows": len(df),
        "missing_values_found": missing_total,
        "missing_by_column": missing_by_col,
        "duplicates_removed": duplicate_rows,
        "negative_amounts_removed": negative_amounts,
    }
    return df, audit


def _plot_class_imbalance(df: pd.DataFrame, out_path: Path) -> None:
    """Plot linear and log-scale class distribution highlighting extreme imbalance."""
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    labels = ["Safe (0)", "Fraud (1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    pcts = [v / len(df) * 100 for v in values]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Linear count bar chart
    bars0 = axes[0].bar(labels, values, color=[SAFE_COLOR, FRAUD_COLOR], width=0.55)
    axes[0].set_title("Class Distribution (Linear Scale)", fontweight="bold")
    axes[0].set_ylabel("Number of Transactions")
    for bar, val, pct in zip(bars0, values, pcts):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + max(values) * 0.02,
            f"{val:,}\n({pct:.3f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(values) * 1.2)

    # Log scale bar chart so fraud bar is clearly visible
    bars1 = axes[1].bar(labels, values, color=[SAFE_COLOR, FRAUD_COLOR], width=0.55)
    axes[1].set_yscale("log")
    axes[1].set_title("Class Distribution (Log Scale)", fontweight="bold")
    axes[1].set_ylabel("Number of Transactions (log)")
    for bar, val in zip(bars1, values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.35,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    axes[1].set_ylim(1, max(values) * 5)

    fig.suptitle(
        "Extreme Class Imbalance — Why Accuracy Is Misleading for Fraud Detection",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_amount_distribution(df: pd.DataFrame, out_path: Path) -> None:
    """Plot transaction amount distributions comparing Safe vs Fraud."""
    safe_amt = df.loc[df[TARGET_COLUMN] == 0, "Amount"]
    fraud_amt = df.loc[df[TARGET_COLUMN] == 1, "Amount"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Log1p histogram density overlay
    sns.histplot(
        np.log1p(safe_amt),
        bins=60,
        stat="density",
        color=SAFE_COLOR,
        alpha=0.55,
        label=f"Safe (median=${safe_amt.median():.2f})",
        ax=axes[0],
    )
    sns.histplot(
        np.log1p(fraud_amt),
        bins=35,
        stat="density",
        color=FRAUD_COLOR,
        alpha=0.65,
        label=f"Fraud (median=${fraud_amt.median():.2f})",
        ax=axes[0],
    )
    axes[0].set_title("Log-Transformed Amount Density (Safe vs Fraud)", fontweight="bold")
    axes[0].set_xlabel("log(1 + Amount in USD)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    # Box plot (capped at 99.5th percentile for readability)
    cap = float(df["Amount"].quantile(0.995))
    plot_df = df[df["Amount"] <= cap].copy()
    plot_df["Label"] = plot_df[TARGET_COLUMN].map({0: "Safe", 1: "Fraud"})
    sns.boxplot(
        data=plot_df,
        x="Label",
        y="Amount",
        hue="Label",
        palette={"Safe": SAFE_COLOR, "Fraud": FRAUD_COLOR},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title(f"Amount Spread by Class (≤ 99.5th pct: ${cap:,.0f})", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Transaction Amount (USD)")

    fig.suptitle("Transaction Amount Analysis", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_time_distribution(df: pd.DataFrame, out_path: Path) -> None:
    """Plot transaction timing over 48 hours and hour-of-day fraud rate."""
    temp = df[["Time", TARGET_COLUMN]].copy()
    temp["Hour48"] = temp["Time"] / 3600.0
    temp["HourOfDay"] = (temp["Time"] / 3600.0) % 24.0
    temp["HourBin"] = temp["HourOfDay"].astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Normalized density over 48 hours
    sns.kdeplot(
        temp.loc[temp[TARGET_COLUMN] == 0, "Hour48"],
        color=SAFE_COLOR,
        fill=True,
        alpha=0.35,
        label="Safe",
        ax=axes[0],
        bw_adjust=0.6,
    )
    sns.kdeplot(
        temp.loc[temp[TARGET_COLUMN] == 1, "Hour48"],
        color=FRAUD_COLOR,
        fill=True,
        alpha=0.35,
        label="Fraud",
        ax=axes[0],
        bw_adjust=0.6,
    )
    axes[0].set_title("Transaction Density Over 48-Hour Window", fontweight="bold")
    axes[0].set_xlabel("Elapsed Time (hours)")
    axes[0].set_ylabel("Density")
    axes[0].set_xlim(0, 48)
    axes[0].legend()

    # Fraud rate by hour of day
    hourly = temp.groupby("HourBin")[TARGET_COLUMN].agg(["count", "sum"])
    hourly["fraud_rate_pct"] = (hourly["sum"] / hourly["count"]) * 100
    axes[1].bar(hourly.index, hourly["fraud_rate_pct"], color=ACCENT_COLOR, alpha=0.85)
    axes[1].axhline(
        df[TARGET_COLUMN].mean() * 100,
        color=FRAUD_COLOR,
        linestyle="--",
        linewidth=1.6,
        label=f"Overall avg ({df[TARGET_COLUMN].mean() * 100:.2f}%)",
    )
    axes[1].set_title("Fraud Rate by Hour of Day", fontweight="bold")
    axes[1].set_xlabel("Hour of Day (0–23)")
    axes[1].set_ylabel("Fraud Rate (%)")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend()

    fig.suptitle("Temporal Patterns in Transactions & Fraud", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_top_feature_correlations(df: pd.DataFrame, out_path: Path) -> None:
    """Plot top absolute correlations with Class (fraud label)."""
    corrs = df[FEATURE_COLUMNS].corrwith(df[TARGET_COLUMN]).sort_values()
    top_neg = corrs.head(7)
    top_pos = corrs.tail(7)
    selected = pd.concat([top_neg, top_pos]).sort_values()

    colors = [FRAUD_COLOR if v < 0 else ACCENT_COLOR for v in selected.values]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(selected.index, selected.values, color=colors)
    ax.axvline(0, color="#374151", linewidth=0.9)
    ax.set_title("Top Features Correlated with Fraud (Class = 1)", fontweight="bold")
    ax.set_xlabel("Pearson Correlation with Class")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_eda(dataset_path: Path = DATASET_PATH, save_plots: bool = True) -> dict:
    """Execute full cleaning + EDA workflow and persist summary + plots."""
    ensure_directories()
    raw_df = load_or_create_dataset(dataset_path=dataset_path)
    df, audit = clean_dataset(raw_df)

    n_total = len(df)
    n_fraud = int(df[TARGET_COLUMN].sum())
    n_safe = n_total - n_fraud
    fraud_pct = (n_fraud / n_total) * 100
    safe_amt = df.loc[df[TARGET_COLUMN] == 0, "Amount"]
    fraud_amt = df.loc[df[TARGET_COLUMN] == 1, "Amount"]

    summary = {
        "audit": audit,
        "total_transactions": n_total,
        "safe_count": n_safe,
        "fraud_count": n_fraud,
        "fraud_rate_pct": round(fraud_pct, 4),
        "imbalance_ratio": f"1 : {round(n_safe / max(n_fraud, 1), 1)}",
        "naive_accuracy_pct": round((n_safe / n_total) * 100, 4),
        "amount_stats": {
            "safe_mean": round(float(safe_amt.mean()), 2),
            "safe_median": round(float(safe_amt.median()), 2),
            "safe_max": round(float(safe_amt.max()), 2),
            "fraud_mean": round(float(fraud_amt.mean()), 2),
            "fraud_median": round(float(fraud_amt.median()), 2),
            "fraud_max": round(float(fraud_amt.max()), 2),
        },
        "time_range_hours": round(float(df["Time"].max() - df["Time"].min()) / 3600.0, 2),
        "top_correlated_features": (
            df[[*PCA_FEATURES, "Amount", "Time"]]
            .corrwith(df[TARGET_COLUMN])
            .abs()
            .sort_values(ascending=False)
            .head(8)
            .round(4)
            .to_dict()
        ),
        "plots_saved": [],
    }

    if save_plots:
        plots = [
            (PLOTS_DIR / "01_class_imbalance.png", _plot_class_imbalance),
            (PLOTS_DIR / "02_amount_distribution.png", _plot_amount_distribution),
            (PLOTS_DIR / "03_time_distribution.png", _plot_time_distribution),
            (PLOTS_DIR / "04_feature_correlations.png", _plot_top_feature_correlations),
        ]
        for path, fn in plots:
            fn(df, path)
            summary["plots_saved"].append(str(path.relative_to(PLOTS_DIR.parent.parent)))

    EDA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== EDA SUMMARY ===")
    print(f"Rows (raw -> clean): {audit['initial_rows']:,} -> {audit['cleaned_rows']:,}")
    print(f"Missing values found: {audit['missing_values_found']} | Duplicates removed: {audit['duplicates_removed']}")
    print(f"Class balance: Safe={n_safe:,} | Fraud={n_fraud:,} ({fraud_pct:.3f}% | ratio {summary['imbalance_ratio']})")
    print(f"Naive 'always Safe' accuracy: {summary['naive_accuracy_pct']:.3f}%  <-- Why accuracy is useless!")
    print(
        f"Amount (Safe): mean=${summary['amount_stats']['safe_mean']:.2f}, "
        f"median=${summary['amount_stats']['safe_median']:.2f}, max=${summary['amount_stats']['safe_max']:,.2f}"
    )
    print(
        f"Amount (Fraud): mean=${summary['amount_stats']['fraud_mean']:.2f}, "
        f"median=${summary['amount_stats']['fraud_median']:.2f}, max=${summary['amount_stats']['fraud_max']:,.2f}"
    )
    print(f"Saved summary to {EDA_SUMMARY_PATH}")
    if save_plots:
        print(f"Saved {len(summary['plots_saved'])} plots to {PLOTS_DIR}")

    return summary


if __name__ == "__main__":
    run_eda()
