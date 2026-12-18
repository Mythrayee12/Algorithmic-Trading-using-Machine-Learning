# Comparative Analysis of Machine Learning Models for Stock Price Prediction

## Overview
This repository provides an end-to-end machine learning framework and interactive dashboard for evaluating stock price forecasting models on financial time series. It compares linear, tree-based ensemble, and kernel regression paradigms using standard econometric metrics.

### Key Capabilities
1. **Automated Data Pipeline:** Automated ingestion of daily OHLCV historical market data via `yfinance` with local caching.
2. **Technical Feature Engineering:** 23 technical and momentum features including moving averages (SMA, EMA), Bollinger Bands, Relative Strength Index (RSI), MACD, and rolling volatility.
3. **Data Leakage Prevention:** Strict chronological train-test split (no random shuffling) preserving the temporal autocorrelation of financial series.
4. **Model Architectures:**
   - **Linear Regression (OLS):** Parametric baseline.
   - **Random Forest Regressor:** Bagging ensemble of 100 decorrelated decision trees.
   - **Support Vector Regressor (SVR):** Non-linear margin optimization with RBF kernel.
   - **Gradient Boosting Regressor:** Sequential boosting on pseudo-residuals.
5. **Evaluation Benchmark:** Quantitative assessment using MAE, RMSE, R² Score, MAPE, and Directional Accuracy.
6. **Interactive Dashboard:** Streamlit application featuring candlestick charts, technical indicators, residual error distributions, and one-step-ahead forecasts.

---

## Directory Structure
```
algorithmic trading/
├── app.py                   # Streamlit web dashboard
├── train_and_evaluate.py    # Command-line evaluation pipeline
├── run_dashboard.sh         # Dashboard launch script
├── requirements.txt         # Package dependencies
├── src/
│   └── model_pipeline.py    # Ingestion, feature engineering, and model training
├── data/                    # Historical market cache (AAPL, MSFT, NVDA, etc.)
└── reports/                 # Benchmark tables and analytical plots
```

---

## Getting Started

### 1. Environment Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Dashboard
```bash
./run_dashboard.sh
```
Or alternatively:
```bash
./venv/bin/python3 -m streamlit run app.py
```
Open `http://localhost:8501` in your browser.

### 3. Command-Line Execution
Run the automated pipeline for command-line metric evaluation and static plot generation:
```bash
./venv/bin/python3 train_and_evaluate.py --ticker AAPL --period 2y
```
Output tables and figures are exported to the `reports/` directory.

---

## Model Benchmark Summary (AAPL 2-Year Dataset)

| Model Architecture | MAE ($) | RMSE ($) | R² Score | MAPE (%) | Directional Accuracy (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** | **$3.84** | **$5.24** | **0.9531** | **1.26%** | **47.52%** |
| **Linear Regression** | $4.01 | $5.42 | 0.9497 | 1.31% | 48.94% |
| **Support Vector Regressor (SVR)** | $4.17 | $5.47 | 0.9489 | 1.36% | 45.39% |
| **Gradient Boosting Regressor** | $4.63 | $6.00 | 0.9386 | 1.51% | 48.23% |

*Evaluated on out-of-sample chronological test partition without data leakage.*
