#!/usr/bin/env bash
# End-to-end launcher for the Credit Card Fraud Detection System (Linux/macOS/Git Bash)
# Usage:
#   ./run.sh pipeline    # Run EDA + train models
#   ./run.sh api         # Start FastAPI server
#   ./run.sh simulator   # Start live transaction simulator
#   ./run.sh dashboard   # Start Streamlit dashboard
#   ./run.sh demo        # Train if needed, then start API + simulator + dashboard

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [[ -x ".venv/bin/python" ]]; then
  PYTHON=".venv/bin/python"
  UVICORN=".venv/bin/uvicorn"
  STREAMLIT=".venv/bin/streamlit"
elif [[ -x ".venv/Scripts/python.exe" ]]; then
  PYTHON=".venv/Scripts/python.exe"
  UVICORN=".venv/Scripts/uvicorn.exe"
  STREAMLIT=".venv/Scripts/streamlit.exe"
else
  PYTHON="python"
  UVICORN="uvicorn"
  STREAMLIT="streamlit"
fi

CMD="${1:-help}"

case "$CMD" in
  pipeline)
    "$PYTHON" -m src.eda
    "$PYTHON" -m src.train
    ;;
  eda)
    "$PYTHON" -m src.eda
    ;;
  train)
    "$PYTHON" -m src.train
    ;;
  api)
    "$UVICORN" api.main:app --host 127.0.0.1 --port 8000 --reload
    ;;
  simulator)
    "$PYTHON" -m src.simulator --api-url http://127.0.0.1:8000 --interval 1.0 --fraud-rate 0.02
    ;;
  dashboard)
    "$STREAMLIT" run dashboard/app.py --server.port 8501
    ;;
  demo)
    if [[ ! -f "models/best_model.joblib" ]]; then
      "$PYTHON" -m src.eda
      "$PYTHON" -m src.train
    fi
    "$UVICORN" api.main:app --host 127.0.0.1 --port 8000 &
    API_PID=$!
    trap 'kill $API_PID $SIM_PID 2>/dev/null || true' EXIT
    sleep 2
    "$PYTHON" -m src.simulator --api-url http://127.0.0.1:8000 --interval 1.0 --fraud-rate 0.02 &
    SIM_PID=$!
    "$STREAMLIT" run dashboard/app.py --server.port 8501
    ;;
  *)
    echo "Usage: ./run.sh {pipeline|eda|train|api|simulator|dashboard|demo}"
    exit 1
    ;;
esac
