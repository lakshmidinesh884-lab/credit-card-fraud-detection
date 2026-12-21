# Real-Time Credit Card Fraud Detection System

A portfolio-ready, end-to-end **real-time credit card fraud detection system** that combines an imbalance-aware machine learning pipeline (`SMOTE` + `XGBoost`), a low-latency **FastAPI** scoring service, a live **transaction stream simulator**, and an auto-refreshing **Streamlit + Plotly** monitoring dashboard.

---

## Problem Statement

Credit card fraud is an **extremely imbalanced classification problem**: only **~0.2%** of transactions are fraudulent (roughly 1 fraud for every 500 legitimate transactions).

Because of this imbalance:
- A naive model that predicts **"Safe"** for every transaction achieves **99.8% accuracy** while catching **0% of fraud**.
- This project optimizes for **PR-AUC (Average Precision)**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC** instead of accuracy.
- To prevent **data leakage**, the dataset is split into stratified train/validation/test sets **before** fitting `RobustScaler` or applying `SMOTE` (oversampling is performed strictly inside each training pipeline).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Data["1. Data & EDA"]
        A["creditcard.csv<br/>(Kaggle or synthetic ~0.2% fraud)"] --> B["src/eda.py<br/>Clean, audit & save plots"]
    end

    subgraph ML["2. Training Pipeline (SMOTE)"]
        B --> C["src/train.py<br/>Stratified Split → RobustScaler → SMOTE"]
        C --> D["Logistic Regression | Random Forest | XGBoost"]
        D --> E["models/best_model.joblib<br/>(Selected by PR-AUC)"]
    end

    subgraph Live["3. Real-Time Serving & Monitoring"]
        F["src/simulator.py<br/>Live stream (~2% fraud injected, 1 tx/s)"] -->|POST /predict| G["api/main.py<br/>FastAPI Scoring Service"]
        E --> G
        G -->|GET /transactions & /metrics| H["dashboard/app.py<br/>Streamlit + Plotly Live Dashboard"]
        G --> I["data/live_transactions.jsonl<br/>Persistent log"]
    end
```

---

## Tech Stack

- **Data & ML:** Python 3.13, Pandas, NumPy, SciPy, Scikit-learn, XGBoost, imbalanced-learn (`SMOTE`), Joblib
- **Visualization:** Matplotlib, Seaborn, Plotly
- **API Serving:** FastAPI, Uvicorn, Pydantic
- **Live Dashboard:** Streamlit (auto-refresh via `st.fragment`) + Plotly

---

## Project Structure

```text
credit-card-fraud-detection/
├── api/
│   ├── __init__.py
│   ├── main.py                  # FastAPI app (/health, /predict, /transactions, /metrics, /reset)
│   └── schemas.py               # Pydantic request/response models
├── dashboard/
│   ├── __init__.py
│   └── app.py                   # Auto-refreshing Streamlit + Plotly dashboard
├── data/
│   ├── creditcard.csv           # Generated synthetic fallback (~0.2% fraud) or Kaggle CSV
│   ├── eda_summary.json         # Cleaning audit & descriptive statistics
│   └── live_transactions.jsonl  # Persistent log of scored live transactions
├── models/
│   ├── best_model.joblib        # Saved best Pipeline (RobustScaler + XGBoost)
│   ├── model_comparison.csv     # Side-by-side model evaluation metrics
│   ├── model_metadata.json      # Threshold, confusion matrices, feature list
│   └── plots/                   # Saved EDA & evaluation figures (01..08)
├── notebooks/
│   └── 01_eda_and_modeling.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py                # Centralized paths and default parameters
│   ├── data_generator.py        # Realistic synthetic dataset generator (~0.2% fraud)
│   ├── eda.py                   # Cleaning, imbalance audit, and EDA plots
│   ├── simulator.py             # Live transaction streaming simulator (~2% fraud)
│   └── train.py                 # SMOTE training, threshold tuning, evaluation, selection
├── Makefile                     # Task shortcuts (Unix/macOS)
├── run.sh                       # Launcher script (Linux/macOS/Git Bash)
├── run.ps1                      # Launcher script (Windows PowerShell)
├── requirements.txt
└── README.md
```

---

## Dataset

This project expects the Kaggle [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset at `data/creditcard.csv`.

If `data/creditcard.csv` is not present, `src/data_generator.py` automatically generates a realistic synthetic dataset with the exact same schema (`Time`, `V1`–`V28`, `Amount`, `Class`):
- **100,000 transactions** over a 48-hour window
- **99,800 Safe** (99.80%) and **200 Fraud** (0.20%, ratio `1 : 499.0`)
- Diurnal activity patterns, right-skewed legitimate amounts (`median=$34.65`), and bimodal fraud amounts (`median=$90.73`, card-testing micro-charges + large cash-outs)

---

## Setup Instructions

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
cd credit-card-fraud-detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
cd credit-card-fraud-detection
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the EDA and Training Pipeline

```bash
python -m src.eda
python -m src.train
```

*(Optionally place the real Kaggle `creditcard.csv` inside `data/` before running the commands above.)*

### 3. Launch the Real-Time System (3 Terminals)

**Terminal 1 — FastAPI Prediction API:**
```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```
Interactive API docs: http://127.0.0.1:8000/docs

**Terminal 2 — Transaction Stream Simulator (~2% fraud, 1 tx/sec):**
```bash
python -m src.simulator --api-url http://127.0.0.1:8000 --interval 1.0 --fraud-rate 0.02
```

**Terminal 3 — Streamlit Live Dashboard:**
```bash
streamlit run dashboard/app.py --server.port 8501
```
Dashboard URL: http://localhost:8501

**Quick shortcuts:**
- Linux/macOS/Git Bash: `./run.sh pipeline` | `./run.sh api` | `./run.sh simulator` | `./run.sh dashboard` | `./run.sh demo`
- Make: `make all` | `make api` | `make simulator` | `make dashboard`
- Windows PowerShell: `.\run.ps1 pipeline` | `.\run.ps1 api` | `.\run.ps1 simulator` | `.\run.ps1 dashboard`

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service status, loaded model name, threshold, uptime |
| `POST` | `/predict` | Score one transaction and return `fraud_probability`, `label` (`Fraud`/`Safe`), `risk_level`, and `latency_ms` |
| `GET` | `/transactions?limit=200` | Recent scored transactions for dashboard feed |
| `GET` | `/metrics` | Live KPI totals (transactions, fraud count, fraud rate, money saved) |
| `GET` | `/model-info` | Saved training metadata and model comparison results |
| `POST` | `/reset` | Clear the live transaction stream buffer and log file |

---

## Model Evaluation Results

Evaluated on the **untouched, stratified test set** of **20,000 transactions** (19,960 Safe, 40 Fraud — 0.200% fraud rate). Decision thresholds were tuned strictly on a held-out validation split to maximize F1-Score.

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Tuned Threshold | Train Time (s) | TN / FP / FN / TP |
|-------|-----------|--------|----------|---------|--------|-----------------|----------------|-------------------|
| **XGBoost (Best)** | **0.8205** | 0.8000 | **0.8101** | 0.9728 | **0.8387** | 0.770 | 7.34 | 19,953 / 7 / 8 / 32 |
| Logistic Regression | 0.7174 | **0.8250** | 0.7674 | 0.9688 | 0.8374 | 0.950 | 0.97 | 19,947 / 13 / 7 / 33 |
| Random Forest | 0.7949 | 0.7750 | 0.7848 | **0.9906** | 0.8188 | 0.454 | 58.84 | 19,952 / 8 / 9 / 31 |

- **Selected model:** `XGBoost` saved to `models/best_model.joblib` (`0.561 MB`), achieving the highest **PR-AUC (`0.8387`)**, **Precision (`0.8205`)**, and **F1-Score (`0.8101`)** with sub-millisecond batch-averaged scoring (`0.0012 ms/tx`).
- **Why not accuracy?** A trivial classifier predicting all `Safe` would score `99.80%` accuracy while missing all 40 fraud cases (`Recall = 0.000`).

---

## Screenshots & Saved Plots

### EDA Plots
| Class Imbalance | Amount Distribution |
|---|---|
| ![Class Imbalance](models/plots/01_class_imbalance.png) | ![Amount Distribution](models/plots/02_amount_distribution.png) |

| Time Distribution | Feature Correlations |
|---|---|
| ![Time Distribution](models/plots/03_time_distribution.png) | ![Feature Correlations](models/plots/04_feature_correlations.png) |

### Model Evaluation Plots
| Model Comparison | ROC & PR Curves |
|---|---|
| ![Model Comparison](models/plots/05_model_comparison.png) | ![ROC and PR Curves](models/plots/06_roc_pr_curves.png) |

| Confusion Matrices | Top Features (XGBoost) |
|---|---|
| ![Confusion Matrices](models/plots/07_confusion_matrices.png) | ![Feature Importance](models/plots/08_feature_importance.png) |

### Live Dashboard Preview
> Run `uvicorn api.main:app`, `python -m src.simulator`, and `streamlit run dashboard/app.py`, then capture and save a live screenshot here (e.g., `models/plots/live_dashboard.png`).

---

## License

Built for educational and portfolio demonstration purposes.
