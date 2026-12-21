"""Real-Time Credit Card Fraud Detection Dashboard (Streamlit + Plotly).

Features:
  - Auto-refreshing live feed via native `st.fragment(run_every=...)`
  - Prominent alert banner whenever fraudulent transactions are detected
  - KPI cards: Total Transactions, Fraud Count, Fraud Rate, Money Saved
  - Plotly line chart of Safe vs Fraud transactions over time
  - Plotly histogram of fraud probability distribution with threshold marker
  - Color-coded live transaction table (red for Fraud, green for Safe)
  - Model Evaluation & EDA tab displaying saved metrics table and charts

Run:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# Ensure project root is importable when launched via `streamlit run dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BEST_MODEL_PATH,
    DEFAULT_API_URL,
    DEFAULT_DECISION_THRESHOLD,
    FEATURE_COLUMNS,
    LIVE_LOG_PATH,
    MAX_LIVE_TRANSACTIONS_BUFFER,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    PCA_FEATURES,
    PLOTS_DIR,
    SCALED_COLUMNS,
)
from src.data_generator import (
    _FRAUD_SHIFT,
    _PCA_STDS,
    _sample_amounts,
    _sample_diurnal_time,
)

# Palette constants
SAFE_HEX = "#10B981"
FRAUD_HEX = "#EF4444"
ACCENT_HEX = "#3B82F6"
WARN_HEX = "#F59E0B"

st.set_page_config(
    page_title="Real-Time Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for executive fintech styling, KPI cards, and alert banner
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .hero-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f3d3e 100%);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 1.15rem 1.5rem;
        margin-bottom: 1.1rem;
        color: #f8fafc;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.92rem;
        color: #cbd5e1;
        margin: 0.25rem 0 0 0;
    }
    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.45rem;
    }
    .pill-online {
        background: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.45);
    }
    .pill-offline {
        background: rgba(239, 68, 68, 0.18);
        color: #fca5a5;
        border: 1px solid rgba(239, 68, 68, 0.45);
    }
    .pill-demo {
        background: rgba(59, 130, 246, 0.18);
        color: #93c5fd;
        border: 1px solid rgba(59, 130, 246, 0.45);
    }
    .fraud-banner {
        background: linear-gradient(90deg, rgba(185, 28, 28, 0.94), rgba(220, 38, 38, 0.88));
        border: 1px solid #fca5a5;
        border-radius: 12px;
        padding: 0.9rem 1.25rem;
        color: #ffffff;
        margin-bottom: 1rem;
        box-shadow: 0 4px 18px rgba(239, 68, 68, 0.28);
    }
    .safe-banner {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 12px;
        padding: 0.75rem 1.15rem;
        margin-bottom: 1rem;
        font-weight: 500;
    }
    .kpi-card {
        background: rgba(15, 23, 42, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.3);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.80rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.72;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0.2rem 0;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.8rem;
        opacity: 0.78;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def fetch_api_status(api_url: str) -> dict | None:
    """Ping FastAPI `/health` endpoint."""
    try:
        resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=1.5)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def _classify_risk(probability: float, threshold: float) -> str:
    """Map fraud probability to a human-readable risk tier."""
    if probability >= max(0.85, threshold):
        return "Critical"
    if probability >= threshold:
        return "High"
    if probability >= threshold * 0.5:
        return "Medium"
    return "Low"


def _summarize_records(records: list[dict]) -> dict[str, Any]:
    """Compute live KPI aggregates from a list of scored transaction dicts."""
    total = len(records)
    fraud_recs = [r for r in records if r.get("is_fraud")]
    fraud_count = len(fraud_recs)
    saved = sum(float(r.get("amount", 0.0)) for r in fraud_recs)
    return {
        "total_transactions": total,
        "fraud_count": fraud_count,
        "safe_count": max(total - fraud_count, 0),
        "fraud_rate_pct": round((fraud_count / total) * 100.0, 2) if total else 0.0,
        "money_saved": round(saved, 2),
        "avg_fraud_probability": round(
            sum(float(r.get("fraud_probability", 0.0)) for r in records) / total, 4
        )
        if total
        else 0.0,
        "avg_latency_ms": round(
            sum(float(r.get("latency_ms", 0.0)) for r in records) / total, 2
        )
        if total
        else 0.0,
        "latest_fraud": fraud_recs[-1] if fraud_recs else None,
        "model_name": records[-1].get("model_name", "unknown") if total else "XGBoost",
        "threshold": float(records[-1].get("threshold", DEFAULT_DECISION_THRESHOLD))
        if total
        else DEFAULT_DECISION_THRESHOLD,
    }


def _sample_single_tx_features(
    rng: np.random.Generator, is_fraud: bool
) -> tuple[pd.DataFrame, float]:
    """Generate one synthetic 30-feature transaction matching Kaggle creditcard.csv."""
    if not is_fraud:
        v = rng.normal(loc=0.0, scale=_PCA_STDS)
        if rng.random() < 0.0007:
            for feat, shift in _FRAUD_SHIFT.items():
                v[PCA_FEATURES.index(feat)] += shift * rng.uniform(0.35, 0.90)
    else:
        v = rng.normal(loc=0.0, scale=_PCA_STDS * 1.15)
        archetype = int(rng.choice([0, 1, 2], p=[0.60, 0.28, 0.12]))
        for feat, shift in _FRAUD_SHIFT.items():
            strength = (
                rng.uniform(0.80, 1.35)
                if archetype == 0
                else (rng.uniform(0.45, 0.90) if archetype == 1 else rng.uniform(0.15, 0.40))
            )
            v[PCA_FEATURES.index(feat)] += shift * strength
        if archetype == 1:
            v[PCA_FEATURES.index("V14")] -= 0.9 * abs(v[PCA_FEATURES.index("V10")])
            if v[PCA_FEATURES.index("V11")] > 0:
                v[PCA_FEATURES.index("V12")] -= 0.6

    tx_time = float(np.round(_sample_diurnal_time(rng, 1, is_fraud=is_fraud)[0], 0))
    tx_amount = float(_sample_amounts(rng, 1, is_fraud=is_fraud)[0])

    row: dict[str, float] = {"Time": tx_time}
    for i, col in enumerate(PCA_FEATURES):
        row[col] = float(round(float(v[i]), 6))
    row["Amount"] = tx_amount
    return pd.DataFrame([row], columns=FEATURE_COLUMNS), tx_amount


def _build_fallback_demo_model() -> tuple[Any, dict[str, Any]]:
    """Train a lightweight in-memory XGBoost model if unpickling fails in cloud."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler
    from xgboost import XGBClassifier

    rng = np.random.default_rng(42)
    n_safe, n_fraud = 6000, 120
    v_safe = rng.normal(0.0, _PCA_STDS, size=(n_safe, len(PCA_FEATURES)))
    v_fraud = rng.normal(0.0, _PCA_STDS * 1.15, size=(n_fraud, len(PCA_FEATURES)))
    for feat, shift in _FRAUD_SHIFT.items():
        idx = PCA_FEATURES.index(feat)
        v_fraud[:, idx] += shift * rng.uniform(0.6, 1.3, size=n_fraud)

    X_safe = pd.DataFrame(v_safe, columns=PCA_FEATURES)
    X_safe.insert(0, "Time", _sample_diurnal_time(rng, n_safe, is_fraud=False))
    X_safe["Amount"] = _sample_amounts(rng, n_safe, is_fraud=False)

    X_fraud = pd.DataFrame(v_fraud, columns=PCA_FEATURES)
    X_fraud.insert(0, "Time", _sample_diurnal_time(rng, n_fraud, is_fraud=True))
    X_fraud["Amount"] = _sample_amounts(rng, n_fraud, is_fraud=True)

    X = pd.concat([X_safe, X_fraud], ignore_index=True)[FEATURE_COLUMNS]
    y = np.array([0] * n_safe + [1] * n_fraud)

    pre = ColumnTransformer(
        transformers=[("scaler", RobustScaler(), SCALED_COLUMNS)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    clf = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.08,
        scale_pos_weight=10.0,
        tree_method="hist",
        random_state=42,
    )
    pipe = Pipeline([("preprocessor", pre), ("classifier", clf)])
    pipe.fit(X, y)
    return pipe, {
        "best_model": "XGBoost (cloud fallback)",
        "decision_threshold": 0.65,
    }


@st.cache_resource(show_spinner=False)
def load_demo_model() -> tuple[Any, dict[str, Any]]:
    """Load saved best_model.joblib (or build an in-memory fallback on version skew)."""
    meta: dict[str, Any] = {}
    if MODEL_METADATA_PATH.exists():
        try:
            meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}

    if BEST_MODEL_PATH.exists():
        try:
            model = joblib.load(BEST_MODEL_PATH)
            if "best_model" not in meta:
                meta["best_model"] = "XGBoost"
            if "decision_threshold" not in meta:
                meta["decision_threshold"] = DEFAULT_DECISION_THRESHOLD
            return model, meta
        except Exception:
            pass

    return _build_fallback_demo_model()


def _score_demo_transaction(
    model: Any,
    meta: dict[str, Any],
    rng: np.random.Generator,
    is_fraud_injected: bool,
    tx_index: int,
    timestamp_utc: datetime,
) -> dict[str, Any]:
    """Generate and score a single transaction in Standalone / Cloud Demo Mode."""
    features_df, amount = _sample_single_tx_features(rng, is_fraud=is_fraud_injected)
    t0 = time.perf_counter()
    fraud_prob = float(model.predict_proba(features_df)[0, 1])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    threshold = float(meta.get("decision_threshold", DEFAULT_DECISION_THRESHOLD))
    is_fraud = fraud_prob >= threshold
    return {
        "transaction_id": f"TX-{tx_index:05d}-{uuid.uuid4().hex[:6].upper()}",
        "timestamp": timestamp_utc.isoformat(),
        "amount": round(float(amount), 2),
        "fraud_probability": round(fraud_prob, 6),
        "label": "Fraud" if is_fraud else "Safe",
        "is_fraud": is_fraud,
        "risk_level": _classify_risk(fraud_prob, threshold),
        "threshold": threshold,
        "model_name": str(meta.get("best_model", "XGBoost")),
        "latency_ms": round(latency_ms, 2),
        "true_label": 1 if is_fraud_injected else 0,
    }


def fetch_demo_data(limit: int, fraud_rate: float) -> tuple[list[dict], dict[str, Any], str]:
    """Run live simulated scoring in session state using the saved ML model."""
    model, meta = load_demo_model()
    if "demo_rng" not in st.session_state:
        st.session_state["demo_rng"] = np.random.default_rng()
    if "demo_txs" not in st.session_state:
        st.session_state["demo_txs"] = []
    if "demo_counter" not in st.session_state:
        st.session_state["demo_counter"] = 0

    rng: np.random.Generator = st.session_state["demo_rng"]
    txs: list[dict] = st.session_state["demo_txs"]

    # Seed an initial burst on first visit so charts, KPIs & alert banner render immediately
    if not txs:
        now = datetime.now(timezone.utc)
        seed_count = 30
        guaranteed_fraud_idx = int(rng.integers(seed_count - 12, seed_count - 1))
        for i in range(seed_count):
            st.session_state["demo_counter"] += 1
            inject = (i == guaranteed_fraud_idx) or (rng.random() < fraud_rate)
            ts = now - timedelta(seconds=(seed_count - i) * 2)
            txs.append(
                _score_demo_transaction(
                    model, meta, rng, inject, st.session_state["demo_counter"], ts
                )
            )
    else:
        # Score 1 new real-time transaction per auto-refresh tick
        st.session_state["demo_counter"] += 1
        inject = bool(rng.random() < fraud_rate)
        txs.append(
            _score_demo_transaction(
                model,
                meta,
                rng,
                inject,
                st.session_state["demo_counter"],
                datetime.now(timezone.utc),
            )
        )
        if len(txs) > MAX_LIVE_TRANSACTIONS_BUFFER:
            del txs[:-MAX_LIVE_TRANSACTIONS_BUFFER]

    recent = txs[-limit:]
    metrics = _summarize_records(txs)
    metrics["model_name"] = str(meta.get("best_model", "XGBoost"))
    metrics["threshold"] = float(meta.get("decision_threshold", DEFAULT_DECISION_THRESHOLD))
    return recent, metrics, "demo"


def fetch_live_data(
    api_url: str, limit: int, data_mode: str, demo_fraud_rate: float
) -> tuple[list[dict], dict | None, str]:
    """Fetch recent transactions from FastAPI, local log, or Standalone Demo Mode."""
    if data_mode == "Standalone Demo":
        return fetch_demo_data(limit=limit, fraud_rate=demo_fraud_rate)

    base = api_url.rstrip("/")
    try:
        tx_resp = requests.get(f"{base}/transactions", params={"limit": limit}, timeout=1.5)
        m_resp = requests.get(f"{base}/metrics", timeout=1.5)
        if tx_resp.status_code == 200 and m_resp.status_code == 200:
            return tx_resp.json().get("transactions", []), m_resp.json(), "api"
    except requests.RequestException:
        pass

    # Fallback: read directly from disk log if present
    if data_mode == "FastAPI Live":
        records: list[dict] = []
        if LIVE_LOG_PATH.exists():
            for line in LIVE_LOG_PATH.read_text(encoding="utf-8").splitlines()[-limit:]:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        if not records:
            return [], None, "offline"
        return records, _summarize_records(records), "log_fallback"

    # Auto mode: seamlessly power live interactive cloud demo without a backend server
    return fetch_demo_data(limit=limit, fraud_rate=demo_fraud_rate)


def render_kpi_card(label: str, value: str, subtext: str, accent: str = ACCENT_HEX) -> None:
    """Render a styled KPI metric card."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color: {accent};">{value}</div>
            <div class="kpi-delta">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_transaction_row(row: pd.Series) -> list[str]:
    """Highlight Fraud rows in soft red and Safe rows in soft green."""
    if row["Status"] == "Fraud":
        return [
            "background-color: rgba(239, 68, 68, 0.22); color: #fecaca; font-weight: 600;"
            if _is_dark_hint()
            else "background-color: rgba(239, 68, 68, 0.16); color: #991b1b; font-weight: 600;"
        ] * len(row)
    return [
        "background-color: rgba(16, 185, 129, 0.14); color: #a7f3d0;"
        if _is_dark_hint()
        else "background-color: rgba(16, 185, 129, 0.11); color: #065f46;"
    ] * len(row)


def _is_dark_hint() -> bool:
    """Return True if Streamlit appears to be using a dark base theme."""
    try:
        return st.get_option("theme.base") == "dark"
    except Exception:
        return False


def build_time_series_chart(df: pd.DataFrame) -> go.Figure:
    """Line chart of Safe vs Fraud transactions over time."""
    ts_df = df.copy()
    ts_df["dt"] = pd.to_datetime(ts_df["timestamp"], utc=True, errors="coerce")
    ts_df = ts_df.dropna(subset=["dt"]).sort_values("dt")

    # Bucket dynamically so the chart stays readable whether 20 or 2,000 rows exist
    span_sec = (ts_df["dt"].max() - ts_df["dt"].min()).total_seconds()
    freq = "5s" if span_sec <= 180 else ("15s" if span_sec <= 900 else "1min")
    ts_df["bucket"] = ts_df["dt"].dt.floor(freq)

    grouped = (
        ts_df.groupby(["bucket", "label"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in ("Safe", "Fraud"):
        if col not in grouped.columns:
            grouped[col] = 0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=grouped["bucket"],
            y=grouped["Safe"],
            mode="lines+markers",
            name="Safe Transactions",
            line=dict(color=SAFE_HEX, width=2.5),
            marker=dict(size=6),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grouped["bucket"],
            y=grouped["Fraud"],
            mode="lines+markers",
            name="Fraud Detected",
            line=dict(color=FRAUD_HEX, width=2.8),
            marker=dict(size=8, symbol="diamond"),
            fill="tozeroy",
            fillcolor="rgba(239, 68, 68, 0.18)",
        )
    )
    fig.update_layout(
        title=f"Transactions Over Time ({freq} buckets)",
        xaxis_title="Time (UTC)",
        yaxis_title="Transaction Count",
        hovermode="x unified",
        height=350,
        margin=dict(l=16, r=16, t=46, b=18),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.2)", rangemode="tozero")
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)")
    return fig


def build_probability_distribution_chart(df: pd.DataFrame, threshold: float) -> go.Figure:
    """Histogram showing fraud probability distribution split by label."""
    fig = px.histogram(
        df,
        x="fraud_probability",
        color="label",
        nbins=30,
        barmode="overlay",
        color_discrete_map={"Safe": SAFE_HEX, "Fraud": FRAUD_HEX},
        opacity=0.72,
        labels={"fraud_probability": "Predicted Fraud Probability", "label": "Prediction"},
        title="Fraud Probability Distribution",
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=WARN_HEX,
        line_width=2.2,
        annotation_text=f"Threshold ({threshold:.2f})",
        annotation_position="top right",
        annotation_font_color=WARN_HEX,
    )
    fig.update_layout(
        height=350,
        margin=dict(l=16, r=16, t=46, b=18),
        xaxis=dict(range=[0, 1], gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(title="Count", gridcolor="rgba(148,163,184,0.2)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# --- Sidebar Controls ---
with st.sidebar:
    st.markdown("### Control Panel")
    data_mode = st.selectbox(
        "Data Mode",
        options=["Auto (API → Cloud Demo)", "FastAPI Live", "Standalone Demo"],
        index=0,
        help="Auto connects to FastAPI when available, otherwise runs live in-browser scoring using the saved XGBoost model.",
    )
    api_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL)
    demo_fraud_pct = st.slider(
        "Demo fraud injection (%)",
        min_value=1,
        max_value=15,
        value=4,
        help="Used only in Standalone / Cloud Demo mode.",
    )
    auto_refresh = st.toggle("Auto-refresh live feed", value=True)
    refresh_sec = st.slider("Refresh interval (seconds)", min_value=1, max_value=10, value=2)
    history_window = st.slider("Max transactions loaded", min_value=50, max_value=1000, value=250, step=50)
    status_filter = st.selectbox("Table filter", options=["All", "Fraud only", "Safe only"])

    st.divider()
    if st.button("Reset Live Stream", width="stretch"):
        st.session_state["demo_txs"] = []
        st.session_state["demo_counter"] = 0
        if data_mode != "Standalone Demo":
            try:
                r = requests.post(f"{api_url.rstrip('/')}/reset", timeout=2)
                if r.status_code == 200:
                    st.success("Stream cleared.")
                else:
                    st.warning(f"API returned {r.status_code}")
            except requests.RequestException:
                if LIVE_LOG_PATH.exists():
                    LIVE_LOG_PATH.write_text("", encoding="utf-8")
                st.success("Demo stream reset.")
        else:
            st.success("Demo stream reset.")

    st.divider()
    st.caption(
        "Auto mode connects to FastAPI locally and automatically switches to "
        "live in-browser XGBoost scoring when deployed on Streamlit Cloud."
    )

# --- Header ---
health = None if data_mode == "Standalone Demo" else fetch_api_status(api_url)
if health:
    pill_html = (
        f'<span class="status-pill pill-online">● API Online &bull; '
        f'Model: {health["model_name"]} &bull; Threshold: {health["threshold"]:.2f}</span>'
    )
elif data_mode in ("Auto (API → Cloud Demo)", "Standalone Demo"):
    _demo_model, _demo_meta = load_demo_model()
    pill_html = (
        f'<span class="status-pill pill-demo">● Live Cloud Demo &bull; '
        f'Model: {_demo_meta.get("best_model", "XGBoost")} &bull; '
        f'Threshold: {float(_demo_meta.get("decision_threshold", DEFAULT_DECISION_THRESHOLD)):.2f}</span>'
    )
else:
    pill_html = (
        '<span class="status-pill pill-offline">● API Offline (showing local log if available)</span>'
    )

st.markdown(
    f"""
    <div class="hero-header">
        <p class="hero-title">Real-Time Credit Card Fraud Detection</p>
        <p class="hero-subtitle">
            Live ML scoring monitor powered by FastAPI, SMOTE-balanced pipelines, Plotly &amp; Streamlit
        </p>
        {pill_html}
    </div>
    """,
    unsafe_allow_html=True,
)

tab_live, tab_models = st.tabs(["Live Monitoring", "Model Performance & EDA"])


def render_live_panel() -> None:
    """Render all live KPIs, alert banner, charts, and transaction table."""
    records, metrics, source = fetch_live_data(
        api_url,
        limit=history_window,
        data_mode=data_mode,
        demo_fraud_rate=demo_fraud_pct / 100.0,
    )

    if not records or metrics is None:
        st.info(
            "Waiting for live transactions... Start the API and simulator:\n\n"
            "```bash\n"
            "uvicorn api.main:app --host 127.0.0.1 --port 8000\n"
            "python -m src.simulator\n"
            "```"
        )
        return

    threshold = float(metrics.get("threshold", 0.5))
    latest_fraud = metrics.get("latest_fraud")

    # Alert banner when any fraud has been detected
    if metrics["fraud_count"] > 0 and latest_fraud:
        st.markdown(
            f"""
            <div class="fraud-banner">
                <strong>FRAUD ALERT DETECTED ({metrics['fraud_count']} total blocked)</strong> &mdash;
                Latest flagged: <code>{latest_fraud['transaction_id']}</code> |
                Amount: <strong>${float(latest_fraud['amount']):,.2f}</strong> |
                Probability: <strong>{float(latest_fraud['fraud_probability']) * 100:.1f}%</strong> |
                Risk: <strong>{latest_fraud['risk_level']}</strong> |
                Time: {str(latest_fraud['timestamp'])[:19].replace('T', ' ')} UTC
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="safe-banner">All monitored transactions are currently classified as <strong>Safe</strong>.</div>',
            unsafe_allow_html=True,
        )

    # KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Transactions",
            f"{metrics['total_transactions']:,}",
            f"Avg latency: {metrics['avg_latency_ms']:.2f} ms",
            ACCENT_HEX,
        )
    with c2:
        render_kpi_card(
            "Fraud Count",
            f"{metrics['fraud_count']:,}",
            f"Safe transactions: {metrics['safe_count']:,}",
            FRAUD_HEX,
        )
    with c3:
        render_kpi_card(
            "Fraud Rate",
            f"{metrics['fraud_rate_pct']:.2f}%",
            f"Avg fraud prob: {metrics['avg_fraud_probability']:.4f}",
            WARN_HEX,
        )
    with c4:
        render_kpi_card(
            "Money Saved",
            f"${metrics['money_saved']:,.2f}",
            "Blocked fraudulent volume",
            SAFE_HEX,
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    df = pd.DataFrame(records)

    # Charts Row
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.plotly_chart(build_time_series_chart(df), width="stretch")
    with chart_right:
        st.plotly_chart(build_probability_distribution_chart(df, threshold), width="stretch")

    # Live Transaction Table
    st.markdown("#### Live Transaction Feed")
    table_df = df.copy()
    table_df["Time (UTC)"] = pd.to_datetime(table_df["timestamp"], utc=True, errors="coerce").dt.strftime(
        "%H:%M:%S"
    )
    display_df = pd.DataFrame(
        {
            "Time (UTC)": table_df["Time (UTC)"],
            "Transaction ID": table_df["transaction_id"],
            "Amount ($)": table_df["amount"].map(lambda x: f"${float(x):,.2f}"),
            "Fraud Prob": table_df["fraud_probability"].map(lambda x: f"{float(x):.4f}"),
            "Status": table_df["label"],
            "Risk": table_df["risk_level"],
            "Latency (ms)": table_df["latency_ms"].map(lambda x: f"{float(x):.2f}"),
            "Actual": table_df["true_label"].map(
                lambda x: "Fraud" if x == 1 else ("Safe" if x == 0 else "—")
            ),
        }
    ).iloc[::-1]  # Newest transactions on top

    if status_filter == "Fraud only":
        display_df = display_df[display_df["Status"] == "Fraud"]
    elif status_filter == "Safe only":
        display_df = display_df[display_df["Status"] == "Safe"]

    styled = display_df.head(50).style.apply(style_transaction_row, axis=1)
    st.dataframe(styled, width="stretch", hide_index=True, height=400)

    source_labels = {
        "api": "FastAPI live endpoint",
        "demo": "Standalone / Cloud Live Demo (saved XGBoost model scoring live)",
        "log_fallback": "local JSONL log (fallback)",
    }
    source_label = source_labels.get(source, source)
    st.caption(f"Data source: {source_label} • Showing latest {min(len(display_df), 50)} of {len(display_df)} filtered rows.")


with tab_live:
    if auto_refresh:
        @st.fragment(run_every=f"{refresh_sec}s")
        def _auto_refresh_fragment() -> None:
            render_live_panel()

        _auto_refresh_fragment()
    else:
        render_live_panel()


with tab_models:
    st.markdown("### Saved Model Comparison & Diagnostics")
    if MODEL_METADATA_PATH.exists():
        meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Best Model", meta["best_model"], f"Size: {meta['model_size_mb']} MB", SAFE_HEX)
        with m2:
            render_kpi_card(
                "Best PR-AUC",
                f"{meta['best_metrics']['pr_auc']:.4f}",
                "Primary selection metric",
                ACCENT_HEX,
            )
        with m3:
            render_kpi_card(
                "Best F1-Score",
                f"{meta['best_metrics']['f1_score']:.4f}",
                f"Threshold: {meta['decision_threshold']:.2f}",
                WARN_HEX,
            )
        with m4:
            render_kpi_card(
                "Test Set",
                f"{meta['test_rows']:,}",
                f"Fraud cases: {meta['test_fraud_count']:,}",
                FRAUD_HEX,
            )

    if MODEL_COMPARISON_PATH.exists():
        st.markdown("#### Evaluation Metrics Table")
        comp_df = pd.read_csv(MODEL_COMPARISON_PATH)
        st.dataframe(comp_df, width="stretch", hide_index=True)

    st.markdown("#### Saved Plots")
    plot_files = sorted(PLOTS_DIR.glob("*.png"))
    if plot_files:
        for i in range(0, len(plot_files), 2):
            cols = st.columns(2)
            for col, img_path in zip(cols, plot_files[i : i + 2]):
                with col:
                    caption = img_path.stem.replace("_", " ").title()
                    st.image(str(img_path), caption=caption, width="stretch")
    else:
        st.info("No plots found yet. Run `python -m src.eda` and `python -m src.train`.")
