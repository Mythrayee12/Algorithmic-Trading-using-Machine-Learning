"""
Stock Price Prediction Model Pipeline
FT3 Machine Learning Activity
Handles data fetching, technical indicator engineering, chronological splitting,
model training (Linear Regression, Random Forest, SVR, Gradient Boosting),
performance evaluation (MAE, RMSE, R^2, MAPE), and next-day forecasting.
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Any

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


POPULAR_TICKERS = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corporation",
    "GOOGL": "Alphabet Inc. (Google)",
    "TSLA": "Tesla, Inc.",
    "NVDA": "NVIDIA Corporation",
    "AMZN": "Amazon.com, Inc.",
    "RELIANCE.NS": "Reliance Industries (NSE)",
    "TCS.NS": "Tata Consultancy Services (NSE)",
    "INFY.NS": "Infosys (NSE)"
}


def fetch_stock_data(ticker: str = "AAPL", period: str = "2y", cache_dir: str = "data") -> pd.DataFrame:
    """
    Fetches historical stock OHLCV data from Yahoo Finance.
    Caches to disk for offline access during demonstrations.
    Includes synthetic fallback if network is completely unreachable and cache is missing.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{ticker.replace('/', '_')}.csv")
    
    df = None
    # 1. Attempt live download via yfinance
    try:
        import yfinance as yf
        print(f"[Data] Downloading {ticker} data (period={period})...")
        downloaded = yf.download(ticker, period=period, interval="1d", progress=False)
        if downloaded is not None and not downloaded.empty:
            if isinstance(downloaded.columns, pd.MultiIndex):
                downloaded.columns = downloaded.columns.get_level_values(0)
            df = downloaded.copy()
            # Save to cache
            df.to_csv(cache_path)
            print(f"[Data] Successfully fetched and cached {len(df)} records for {ticker}.")
    except Exception as e:
        print(f"[Data] Live download failed ({e}). Checking local cache...")

    # 2. If live download failed, attempt to read from cache
    if df is None or df.empty:
        if os.path.exists(cache_path):
            print(f"[Data] Loading {ticker} from local cache: {cache_path}")
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        else:
            print(f"[Data] Cache not found. Generating realistic synthetic dataset for {ticker}...")
            df = generate_synthetic_stock_data(ticker)

    # Ensure required columns are present and clean
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required price column: {col}")

    # Standardize index to datetime
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df.dropna(subset=["Close", "Open", "High", "Low"])
    return df


def generate_synthetic_stock_data(ticker: str = "AAPL", days: int = 500) -> pd.DataFrame:
    """Generates synthetic stock data using Geometric Brownian Motion for offline reliability."""
    np.random.seed(42)
    dates = pd.date_range(end=pd.Timestamp.now(), periods=days, freq="B")
    
    # Starting parameters
    s0 = 180.0
    mu = 0.0005
    sigma = 0.018
    
    returns = np.random.normal(mu, sigma, days)
    prices = s0 * np.exp(np.cumsum(returns))
    
    highs = prices * (1 + np.abs(np.random.normal(0.005, 0.004, days)))
    lows = prices * (1 - np.abs(np.random.normal(0.005, 0.004, days)))
    opens = prices * (1 + np.random.normal(0, 0.003, days))
    volumes = np.random.randint(20_000_000, 75_000_000, days)
    
    df = pd.DataFrame({
        "Open": opens,
        "High": highs,
        "Low": lows,
        "Close": prices,
        "Volume": volumes
    }, index=dates)
    df.index.name = "Date"
    return df


def compute_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """
    Computes financial technical indicators and lag features for machine learning.
    """
    df = data.copy()

    # 1. Price Lags (Autoregressive features)
    df["Close_Lag1"] = df["Close"].shift(1)
    df["Close_Lag2"] = df["Close"].shift(2)
    df["Close_Lag3"] = df["Close"].shift(3)
    df["Close_Lag5"] = df["Close"].shift(5)

    # 2. Moving Averages
    df["SMA_5"] = df["Close"].rolling(window=5).mean()
    df["SMA_10"] = df["Close"].rolling(window=10).mean()
    df["SMA_20"] = df["Close"].rolling(window=20).mean()
    df["SMA_50"] = df["Close"].rolling(window=50).mean()
    df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()

    # 3. MACD (Moving Average Convergence Divergence)
    df["MACD"] = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # 4. Bollinger Bands (20-day, 2 std)
    rolling_mean_20 = df["Close"].rolling(window=20).mean()
    rolling_std_20 = df["Close"].rolling(window=20).std()
    df["BB_Upper"] = rolling_mean_20 + (2 * rolling_std_20)
    df["BB_Lower"] = rolling_mean_20 - (2 * rolling_std_20)

    # 5. Relative Strength Index (RSI - 14 days)
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0.0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-9)
    df["RSI_14"] = 100.0 - (100.0 / (1.0 + rs))

    # 6. Volatility & Normalized Intraday Ranges
    df["Daily_Return"] = df["Close"].pct_change()
    df["High_Low_Pct"] = (df["High"] - df["Low"]) / (df["Low"] + 1e-9)
    df["Open_Close_Pct"] = (df["Close"] - df["Open"]) / (df["Open"] + 1e-9)
    df["Volatility_5d"] = df["Close"].rolling(window=5).std()
    df["Volume_Change"] = df["Volume"].pct_change()

    # 7. Supervised Target Setup
    # Stationary target: Price change from day t to day t+1
    df["Target_Diff"] = df["Close"].shift(-1) - df["Close"]
    df["Target_Next_Close"] = df["Close"].shift(-1)

    return df


FEATURE_COLUMNS = [
    "Close", "Open", "High", "Low", "Volume",
    "Close_Lag1", "Close_Lag2", "Close_Lag3", "Close_Lag5",
    "SMA_5", "SMA_10", "SMA_20", "SMA_50",
    "EMA_12", "EMA_26", "MACD", "MACD_Signal",
    "RSI_14", "Daily_Return", "High_Low_Pct", "Open_Close_Pct",
    "Volatility_5d", "Volume_Change"
]


def prepare_datasets(df_engineered: pd.DataFrame, test_size: float = 0.2) -> Dict[str, Any]:
    """
    Prepares train/test datasets chronologically (preserving temporal ordering, shuffle=False).
    Fits standard scaler on training data only to avoid data leakage.
    """
    clean_df = df_engineered.dropna().copy()
    if len(clean_df) < 50:
        raise ValueError(f"Insufficient data points after computing indicators ({len(clean_df)} rows).")

    X = clean_df[FEATURE_COLUMNS]
    y_diff = clean_df["Target_Diff"]
    y_actual = clean_df["Target_Next_Close"]
    base_close = clean_df["Close"]
    dates = clean_df.index

    # Chronological Split
    split_idx = int(len(clean_df) * (1.0 - test_size))
    
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train_diff = y_diff.iloc[:split_idx]
    y_test_diff = y_diff.iloc[split_idx:]
    y_train_actual = y_actual.iloc[:split_idx]
    y_test_actual = y_actual.iloc[split_idx:]
    
    base_train = base_close.iloc[:split_idx]
    base_test = base_close.iloc[split_idx:]
    
    train_dates = dates[:split_idx]
    test_dates = dates[split_idx:]

    # Scaler fitted ONLY on train set
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURE_COLUMNS, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_COLUMNS, index=X_test.index)

    return {
        "clean_df": clean_df,
        "X_train": X_train,
        "X_test": X_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "y_train_diff": y_train_diff,
        "y_test_diff": y_test_diff,
        "y_train_actual": y_train_actual,
        "y_test_actual": y_test_actual,
        "base_train": base_train,
        "base_test": base_test,
        "train_dates": train_dates,
        "test_dates": test_dates,
        "scaler": scaler,
        "split_idx": split_idx
    }


def get_model_instances() -> Dict[str, Tuple[Any, bool]]:
    """
    Instantiates the 3 required Machine Learning models (+ 1 bonus booster):
    1. Linear Regression (Parametric linear baseline)
    2. Random Forest Regressor (Non-linear Bagging Ensemble)
    3. Support Vector Regressor (Kernel-based margin optimization)
    4. Gradient Boosting Regressor (Sequential Boosting Ensemble)
    
    Returns dict: name -> (model_instance, requires_scaling_bool)
    """
    return {
        "Linear Regression": (
            LinearRegression(),
            True
        ),
        "Random Forest": (
            RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1),
            False
        ),
        "Support Vector Regressor (SVR)": (
            SVR(kernel="rbf", C=10.0, epsilon=0.1),
            True
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42),
            False
        )
    }


def train_and_evaluate_all(dataset: Dict[str, Any], selected_model_names: list = None) -> Dict[str, Any]:
    """
    Trains each model, reconstructs actual close prices, computes evaluation metrics,
    and returns comprehensive results for dashboard and reporting.
    """
    model_catalog = get_model_instances()
    if selected_model_names is None:
        selected_model_names = list(model_catalog.keys())

    X_train = dataset["X_train"]
    X_test = dataset["X_test"]
    X_train_scaled = dataset["X_train_scaled"]
    X_test_scaled = dataset["X_test_scaled"]
    y_train_diff = dataset["y_train_diff"]
    base_test = dataset["base_test"]
    y_test_actual = dataset["y_test_actual"]
    test_dates = dataset["test_dates"]

    results = {}
    metrics_list = []

    for name in selected_model_names:
        if name not in model_catalog:
            continue
        model, needs_scaling = model_catalog[name]
        
        # Select scaled or raw inputs
        X_tr = X_train_scaled if needs_scaling else X_train
        X_te = X_test_scaled if needs_scaling else X_test

        # Train model on stationary target
        model.fit(X_tr, y_train_diff)

        # Predict target differences and reconstruct predicted close
        pred_diff = model.predict(X_te)
        pred_close = base_test.values + pred_diff

        # Calculate Evaluation Metrics
        mae = mean_absolute_error(y_test_actual, pred_close)
        mse = mean_squared_error(y_test_actual, pred_close)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test_actual, pred_close)
        mape = np.mean(np.abs((y_test_actual - pred_close) / y_test_actual)) * 100.0
        
        # Directional Accuracy: % of times predicted direction matches actual price direction
        actual_direction = np.sign(y_test_actual.values - base_test.values)
        pred_direction = np.sign(pred_close - base_test.values)
        dir_acc = np.mean(actual_direction == pred_direction) * 100.0

        # Store model results
        results[name] = {
            "model": model,
            "needs_scaling": needs_scaling,
            "pred_close": pd.Series(pred_close, index=test_dates),
            "actual_close": y_test_actual,
            "residuals": pd.Series(y_test_actual.values - pred_close, index=test_dates),
            "metrics": {
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
                "MAPE": mape,
                "Directional_Accuracy": dir_acc
            }
        }

        # Feature importances / coefficients if applicable
        if hasattr(model, "feature_importances_"):
            results[name]["feature_importance"] = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
        elif hasattr(model, "coef_"):
            results[name]["feature_importance"] = pd.Series(np.abs(model.coef_), index=FEATURE_COLUMNS).sort_values(ascending=False)

        metrics_list.append({
            "Model": name,
            "MAE ($)": round(mae, 2),
            "RMSE ($)": round(rmse, 2),
            "R² Score": round(r2, 4),
            "MAPE (%)": round(mape, 2),
            "Directional Accuracy (%)": round(dir_acc, 2)
        })

    metrics_df = pd.DataFrame(metrics_list).sort_values(by="RMSE ($)", ascending=True).reset_index(drop=True)
    return {
        "model_results": results,
        "metrics_summary": metrics_df,
        "best_model_name": metrics_df.iloc[0]["Model"]
    }


def forecast_next_day(df_engineered: pd.DataFrame, dataset: Dict[str, Any], model_results: Dict[str, Any]) -> pd.DataFrame:
    """
    Produces the out-of-sample forecast for the next upcoming trading day.
    Uses the very latest available technical indicators.
    """
    latest_row = df_engineered[FEATURE_COLUMNS].iloc[[-1]].copy()
    latest_close = float(df_engineered["Close"].iloc[-1])
    scaler = dataset["scaler"]
    latest_scaled = pd.DataFrame(scaler.transform(latest_row), columns=FEATURE_COLUMNS, index=latest_row.index)

    forecasts = []
    for name, res in model_results.items():
        model = res["model"]
        needs_scaling = res["needs_scaling"]
        X_input = latest_scaled if needs_scaling else latest_row

        predicted_diff = float(model.predict(X_input)[0])
        predicted_close = latest_close + predicted_diff
        pct_change = (predicted_diff / latest_close) * 100.0
        signal = "Bullish" if predicted_diff > 0 else "Bearish"

        forecasts.append({
            "Model": name,
            "Current Close ($)": round(latest_close, 2),
            "Forecasted Close ($)": round(predicted_close, 2),
            "Expected Change ($)": round(predicted_diff, 2),
            "Expected Return (%)": round(pct_change, 2),
            "Market Signal": signal
        })

    return pd.DataFrame(forecasts)
