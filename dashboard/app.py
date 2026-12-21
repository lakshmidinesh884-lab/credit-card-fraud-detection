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
from pathlib import Path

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
    DEFAULT_API_URL,
    LIVE_LOG_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    PLOTS_DIR,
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
        resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=2)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def fetch_live_data(api_url: str, limit: int) -> tuple[list[dict], dict | None, str]:
    """Fetch recent transactions and KPIs from FastAPI (fallback to JSONL log)."""
    base = api_url.rstrip("/")
    try:
        tx_resp = requests.get(f"{base}/transactions", params={"limit": limit}, timeout=2.5)
        m_resp = requests.get(f"{base}/metrics", timeout=2.5)
        if tx_resp.status_code == 200 and m_resp.status_code == 200:
            return tx_resp.json().get("transactions", []), m_resp.json(), "api"
    except requests.RequestException:
        pass

    # Fallback: read directly from disk log so dashboard remains viewable offline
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

    total = len(records)
    fraud_recs = [r for r in records if r.get("is_fraud")]
    fraud_count = len(fraud_recs)
    saved = sum(float(r.get("amount", 0.0)) for r in fraud_recs)
    metrics = {
        "total_transactions": total,
        "fraud_count": fraud_count,
        "safe_count": total - fraud_count,
        "fraud_rate_pct": round((fraud_count / total) * 100.0, 2),
        "money_saved": round(saved, 2),
        "avg_fraud_probability": round(
            sum(float(r.get("fraud_probability", 0.0)) for r in records) / total, 4
        ),
        "avg_latency_ms": round(
            sum(float(r.get("latency_ms", 0.0)) for r in records) / total, 2
        ),
        "latest_fraud": fraud_recs[-1] if fraud_recs else None,
        "model_name": records[-1].get("model_name", "unknown"),
        "threshold": float(records[-1].get("threshold", 0.5)),
    }
    return records, metrics, "log_fallback"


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
    api_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL)
    auto_refresh = st.toggle("Auto-refresh live feed", value=True)
    refresh_sec = st.slider("Refresh interval (seconds)", min_value=1, max_value=10, value=2)
    history_window = st.slider("Max transactions loaded", min_value=50, max_value=1000, value=250, step=50)
    status_filter = st.selectbox("Table filter", options=["All", "Fraud only", "Safe only"])

    st.divider()
    if st.button("Reset Live Stream", width="stretch"):
        try:
            r = requests.post(f"{api_url.rstrip('/')}/reset", timeout=3)
            if r.status_code == 200:
                st.success("Stream cleared.")
            else:
                st.warning(f"API returned {r.status_code}")
        except requests.RequestException:
            if LIVE_LOG_PATH.exists():
                LIVE_LOG_PATH.write_text("", encoding="utf-8")
            st.info("Cleared local log file.")

    st.divider()
    st.caption(
        "Tip: Run the API and streaming simulator in separate terminals to see "
        "transactions score in real time (~2% fraud injected)."
    )

# --- Header ---
health = fetch_api_status(api_url)
if health:
    pill_html = (
        f'<span class="status-pill pill-online">● API Online &bull; '
        f'Model: {health["model_name"]} &bull; Threshold: {health["threshold"]:.2f}</span>'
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
    records, metrics, source = fetch_live_data(api_url, limit=history_window)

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

    source_label = "FastAPI live endpoint" if source == "api" else "local JSONL log (fallback)"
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
