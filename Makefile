.PHONY: help setup data eda train api simulator dashboard all clean

PYTHON ?= python
API_HOST ?= 127.0.0.1
API_PORT ?= 8000
DASH_PORT ?= 8501

help:
	@echo "Credit Card Fraud Detection System - Commands:"
	@echo "  make setup      - Create venv and install dependencies"
	@echo "  make data       - Generate synthetic creditcard.csv (~0.2% fraud)"
	@echo "  make eda        - Run data cleaning and save EDA plots"
	@echo "  make train      - Train LR, RF, XGBoost with SMOTE & save best model"
	@echo "  make api        - Start FastAPI server on http://$(API_HOST):$(API_PORT)"
	@echo "  make simulator  - Stream random transactions (~2% fraud) to API"
	@echo "  make dashboard  - Launch Streamlit live dashboard"
	@echo "  make all        - Run data -> eda -> train pipeline"
	@echo "  make clean      - Remove live transaction log"

setup:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

data:
	$(PYTHON) -m src.data_generator

eda:
	$(PYTHON) -m src.eda

train:
	$(PYTHON) -m src.train

api:
	uvicorn api.main:app --host $(API_HOST) --port $(API_PORT) --reload

simulator:
	$(PYTHON) -m src.simulator --api-url http://$(API_HOST):$(API_PORT) --interval 1.0 --fraud-rate 0.02

dashboard:
	streamlit run dashboard/app.py --server.port $(DASH_PORT)

all: data eda train

clean:
	rm -f data/live_transactions.jsonl
