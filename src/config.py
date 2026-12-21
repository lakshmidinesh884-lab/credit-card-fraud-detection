"""Centralized configuration and paths for the Fraud Detection System."""

from pathlib import Path

# Project directory structure
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = MODELS_DIR / "plots"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Key artifact paths
DATASET_PATH = DATA_DIR / "creditcard.csv"
EDA_SUMMARY_PATH = DATA_DIR / "eda_summary.json"
LIVE_LOG_PATH = DATA_DIR / "live_transactions.jsonl"

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
MODEL_COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"

# Dataset schema matching Kaggle ULB Credit Card Fraud Detection dataset
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = ["Time", *PCA_FEATURES, "Amount"]
SCALED_COLUMNS = ["Time", "Amount"]
TARGET_COLUMN = "Class"

# Reproducibility & default parameters
RANDOM_STATE = 42
TEST_SIZE = 0.20
DEFAULT_SYNTHETIC_ROWS = 100_000
DEFAULT_SYNTHETIC_FRAUD_RATE = 0.002  # ~0.2% fraud, matching Kaggle (~0.172%)
DEFAULT_DECISION_THRESHOLD = 0.50

# Streaming / API defaults
DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
DEFAULT_API_URL = f"http://{DEFAULT_API_HOST}:{DEFAULT_API_PORT}"
DEFAULT_SIMULATOR_FRAUD_RATE = 0.02  # ~2% injected fraud for live demo visibility
DEFAULT_SIMULATOR_INTERVAL = 1.0  # seconds between transactions
MAX_LIVE_TRANSACTIONS_BUFFER = 5000


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (DATA_DIR, MODELS_DIR, PLOTS_DIR, NOTEBOOKS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
