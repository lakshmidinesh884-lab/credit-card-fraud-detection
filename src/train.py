"""Model training, SMOTE balancing, evaluation, and model selection pipeline.

Strictly prevents data leakage by:
  1. Splitting raw cleaned data into stratified train / test sets FIRST.
  2. Fitting `RobustScaler` ONLY on `Time` and `Amount` inside each model's
     `imblearn.pipeline.Pipeline` during training.
  3. Applying `SMOTE` ONLY on the training fold inside the pipeline (never on
     the validation/test set, which retains the true ~0.2% fraud imbalance).

Compares Logistic Regression, Random Forest, and XGBoost using:
  - Precision
  - Recall
  - F1-Score
  - ROC-AUC
  - PR-AUC (Average Precision — primary selection metric for rare fraud)

Saves:
  - `models/best_model.joblib`        (full fitted Pipeline: scaler + classifier)
  - `models/model_comparison.csv`     (metrics + training time + latency table)
  - `models/model_metadata.json`      (best model details, threshold, confusion matrices)
  - `models/plots/05_*.png .. 08_*.png` (comparison, ROC/PR curves, confusion matrices, feature importance)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from src.config import (
    BEST_MODEL_PATH,
    DATASET_PATH,
    DEFAULT_DECISION_THRESHOLD,
    FEATURE_COLUMNS,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    PLOTS_DIR,
    RANDOM_STATE,
    SCALED_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
    ensure_directories,
)
from src.data_generator import load_or_create_dataset
from src.eda import clean_dataset

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def build_preprocessor() -> ColumnTransformer:
    """Scale `Time` and `Amount` with RobustScaler; pass V1..V28 unchanged."""
    return ColumnTransformer(
        transformers=[
            ("time_amount_scaler", RobustScaler(), SCALED_COLUMNS),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def build_candidate_pipelines() -> dict[str, ImbPipeline]:
    """Construct SMOTE-balanced pipelines for all three candidate models."""
    smote_cfg = {"sampling_strategy": 0.25, "random_state": RANDOM_STATE, "k_neighbors": 5}

    return {
        "Logistic Regression": ImbPipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("smote", SMOTE(**smote_cfg)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        C=0.5,
                        solver="lbfgs",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": ImbPipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("smote", SMOTE(**smote_cfg)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=14,
                        min_samples_leaf=2,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "XGBoost": ImbPipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("smote", SMOTE(**smote_cfg)),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=5,
                        learning_rate=0.06,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        eval_metric="aucpr",
                        tree_method="hist",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def evaluate_model(
    name: str,
    pipeline: ImbPipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = DEFAULT_DECISION_THRESHOLD,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Compute fraud-focused metrics and measure average inference latency."""
    start_inf = time.perf_counter()
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    batch_ms = (time.perf_counter() - start_inf) * 1000.0
    latency_per_tx_ms = batch_ms / max(len(X_test), 1)

    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    metrics = {
        "model": name,
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "avg_latency_ms": round(latency_per_tx_ms, 4),
    }
    return metrics, y_proba, cm


def find_best_threshold(y_val: np.ndarray, y_proba_val: np.ndarray) -> float:
    """Choose probability threshold maximizing F1 on the validation split."""
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_proba_val)
    if len(thresholds) == 0:
        return DEFAULT_DECISION_THRESHOLD
    f1s = (2 * precisions[:-1] * recalls[:-1]) / np.clip(
        precisions[:-1] + recalls[:-1], 1e-12, None
    )
    best_idx = int(np.argmax(f1s))
    return float(np.clip(round(float(thresholds[best_idx]), 3), 0.10, 0.95))


def _plot_model_comparison(results_df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart comparing all key imbalance-aware metrics."""
    metric_cols = ["precision", "recall", "f1_score", "roc_auc", "pr_auc"]
    labels = ["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]

    melted = results_df.melt(
        id_vars="model",
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].map(dict(zip(metric_cols, labels)))

    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="model",
        palette=["#64748B", "#3B82F6", "#10B981"],
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_title("Model Comparison on Held-Out Imbalanced Test Set", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score (higher is better)")
    ax.set_xlabel("")
    ax.legend(title="Model", loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_and_pr_curves(
    y_test: pd.Series,
    probas: dict[str, np.ndarray],
    metrics_by_model: dict[str, dict],
    out_path: Path,
) -> None:
    """Side-by-side ROC and Precision-Recall curves for all models."""
    colors = {
        "Logistic Regression": "#64748B",
        "Random Forest": "#3B82F6",
        "XGBoost": "#10B981",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # ROC curve
    for name, y_proba in probas.items():
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = metrics_by_model[name]["roc_auc"]
        axes[0].plot(fpr, tpr, color=colors.get(name, "#111827"), lw=2.2, label=f"{name} (AUC={auc_val:.4f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#9CA3AF", lw=1.2, label="Random (0.5000)")
    axes[0].set_title("ROC Curve", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")

    # Precision-Recall curve (gold standard for rare fraud)
    baseline = float(y_test.mean())
    for name, y_proba in probas.items():
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        ap_val = metrics_by_model[name]["pr_auc"]
        axes[1].plot(rec, prec, color=colors.get(name, "#111827"), lw=2.2, label=f"{name} (PR-AUC={ap_val:.4f})")
    axes[1].axhline(baseline, linestyle="--", color="#EF4444", lw=1.2, label=f"Baseline ({baseline:.4f})")
    axes[1].set_title("Precision-Recall Curve (Primary Metric)", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim(0, 1.01)
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(loc="lower left")

    fig.suptitle("Discrimination Curves — Test Set Evaluation", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices(
    cms: dict[str, np.ndarray],
    thresholds: dict[str, float],
    out_path: Path,
) -> None:
    """Plot confusion matrix heatmap for each trained model."""
    fig, axes = plt.subplots(1, len(cms), figsize=(4.8 * len(cms), 4.2))
    if len(cms) == 1:
        axes = [axes]

    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Safe", "Pred Fraud"],
            yticklabels=["Actual Safe", "Actual Fraud"],
            ax=ax,
            annot_kws={"fontsize": 11, "fontweight": "bold"},
        )
        ax.set_title(f"{name}\n(threshold={thresholds[name]:.2f})", fontweight="bold")

    fig.suptitle("Confusion Matrices on Test Set", fontsize=13, fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(best_name: str, best_pipeline: ImbPipeline, out_path: Path) -> None:
    """Plot top 15 feature importances (or coefficient magnitudes) of best model."""
    clf = best_pipeline.named_steps["classifier"]
    feature_names = SCALED_COLUMNS + [c for c in FEATURE_COLUMNS if c not in SCALED_COLUMNS]

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        xlabel = "Feature Importance"
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
        xlabel = "Absolute Coefficient Magnitude"
    else:
        return

    imp_series = pd.Series(importances, index=feature_names).sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(imp_series.index, imp_series.values, color="#10B981")
    ax.set_title(f"Top 15 Predictive Features — {best_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_and_select_models(dataset_path: Path = DATASET_PATH) -> dict:
    """Run full train -> SMOTE -> evaluate -> select -> persist pipeline."""
    ensure_directories()
    raw_df = load_or_create_dataset(dataset_path=dataset_path)
    df, _ = clean_dataset(raw_df)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Step 1: Stratified split into train+val (80%) and untouched test (20%)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    # Carve a validation split from training data strictly for threshold tuning
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.15, stratify=y_train_full, random_state=RANDOM_STATE
    )

    print(
        f"\n[train] Data split -> Train: {len(X_train):,} ({int(y_train.sum())} fraud) | "
        f"Val: {len(X_val):,} ({int(y_val.sum())} fraud) | "
        f"Test: {len(X_test):,} ({int(y_test.sum())} fraud)"
    )

    pipelines = build_candidate_pipelines()
    results = []
    probas: dict[str, np.ndarray] = {}
    cms: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}
    metrics_by_model: dict[str, dict] = {}
    fitted_pipelines: dict[str, ImbPipeline] = {}

    for name, pipeline in pipelines.items():
        print(f"\n[train] Training {name} with SMOTE...")
        t0 = time.perf_counter()

        # Fit on train subset to pick optimal F1 threshold without touching test set
        pipeline.fit(X_train, y_train)
        val_proba = pipeline.predict_proba(X_val)[:, 1]
        opt_threshold = find_best_threshold(y_val.to_numpy(), val_proba)
        thresholds[name] = opt_threshold

        # Refit cleanly on full training partition (80%) before scoring untouched test set
        pipeline.fit(X_train_full, y_train_full)
        train_sec = round(time.perf_counter() - t0, 2)

        metrics, y_proba, cm = evaluate_model(
            name=name,
            pipeline=pipeline,
            X_test=X_test,
            y_test=y_test,
            threshold=opt_threshold,
        )
        metrics["threshold"] = round(opt_threshold, 3)
        metrics["train_time_sec"] = train_sec

        # Also record default 0.50 threshold metrics for transparency
        default_metrics, _, _ = evaluate_model(name, pipeline, X_test, y_test, threshold=0.50)
        metrics["f1_at_050"] = default_metrics["f1_score"]

        results.append(metrics)
        probas[name] = y_proba
        cms[name] = cm
        metrics_by_model[name] = metrics
        fitted_pipelines[name] = pipeline

        print(
            f"  -> PR-AUC={metrics['pr_auc']:.4f} | ROC-AUC={metrics['roc_auc']:.4f} | "
            f"Precision={metrics['precision']:.4f} | Recall={metrics['recall']:.4f} | "
            f"F1={metrics['f1_score']:.4f} (thr={opt_threshold:.2f}) | {train_sec:.2f}s"
        )

    results_df = (
        pd.DataFrame(results)
        .sort_values(by=["pr_auc", "f1_score", "recall"], ascending=False)
        .reset_index(drop=True)
    )
    results_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    best_row = results_df.iloc[0].to_dict()
    best_name = str(best_row["model"])
    best_threshold = float(best_row["threshold"])
    best_pipeline = fitted_pipelines[best_name]

    # Save best model pipeline (bundles RobustScaler + classifier; SMOTE skipped on predict)
    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    model_size_mb = round(BEST_MODEL_PATH.stat().st_size / (1024 * 1024), 3)

    # Save evaluation plots
    _plot_model_comparison(results_df, PLOTS_DIR / "05_model_comparison.png")
    _plot_roc_and_pr_curves(y_test, probas, metrics_by_model, PLOTS_DIR / "06_roc_pr_curves.png")
    _plot_confusion_matrices(cms, thresholds, PLOTS_DIR / "07_confusion_matrices.png")
    _plot_feature_importance(best_name, best_pipeline, PLOTS_DIR / "08_feature_importance.png")

    metadata = {
        "best_model": best_name,
        "selection_metric": "pr_auc",
        "decision_threshold": best_threshold,
        "feature_columns": FEATURE_COLUMNS,
        "scaled_columns": SCALED_COLUMNS,
        "model_path": str(BEST_MODEL_PATH.relative_to(BEST_MODEL_PATH.parent.parent)),
        "model_size_mb": model_size_mb,
        "train_rows": int(len(X_train_full)),
        "train_fraud_count": int(y_train_full.sum()),
        "test_rows": int(len(X_test)),
        "test_fraud_count": int(y_test.sum()),
        "best_metrics": best_row,
        "all_models": results_df.to_dict(orient="records"),
        "trained_at_utc": pd.Timestamp.now("UTC").isoformat(),
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== MODEL COMPARISON (sorted by PR-AUC) ===")
    cols = ["model", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "threshold", "train_time_sec"]
    print(results_df[cols].to_string(index=False))
    print(
        f"\n[train] Best model selected: {best_name} "
        f"(PR-AUC={best_row['pr_auc']:.4f}, F1={best_row['f1_score']:.4f}, thr={best_threshold:.2f})\n"
        f"[train] Saved model to {BEST_MODEL_PATH} ({model_size_mb} MB)\n"
        f"[train] Saved comparison to {MODEL_COMPARISON_PATH}\n"
        f"[train] Saved metadata to {MODEL_METADATA_PATH}"
    )
    return metadata


if __name__ == "__main__":
    train_and_select_models()
