"""
Train and Evaluate ML Models for Stock Price Prediction
CLI runner for demo and project evaluation
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.model_pipeline import (
    fetch_stock_data,
    compute_technical_indicators,
    prepare_datasets,
    train_and_evaluate_all,
    forecast_next_day,
    POPULAR_TICKERS
)

def run_pipeline(ticker: str = "AAPL", period: str = "2y", test_size: float = 0.2, save_reports: bool = True):
    print("=" * 80)
    print(f"  Stock Price Prediction Using Machine Learning")
    print(f"  Asset: {ticker} ({POPULAR_TICKERS.get(ticker, 'Custom Asset')})")
    print("=" * 80)

    # 1. Data Collection
    print(f"\n[Step 1/5] Collecting historical data for {ticker}...")
    df = fetch_stock_data(ticker=ticker, period=period)
    print(f"  Total records fetched: {len(df)} days (From {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')})")

    # 2. Feature Engineering
    print(f"\n[Step 2/5] Engineering Technical Indicators (Lags, SMA, EMA, MACD, RSI, Bollinger Bands)...")
    df_engineered = compute_technical_indicators(df)

    # 3. Chronological Train-Test Split & Scaling
    print(f"\n[Step 3/5] Splitting datasets chronologically (Train: {(1-test_size)*100:.0f}%, Test: {test_size*100:.0f}%)...")
    dataset = prepare_datasets(df_engineered, test_size=test_size)
    print(f"  Training samples: {len(dataset['X_train'])}")
    print(f"  Testing samples:  {len(dataset['X_test'])}")

    # 4. Model Training & Evaluation
    print(f"\n[Step 4/5] Training 4 Complementary Machine Learning Models...")
    eval_results = train_and_evaluate_all(dataset)
    metrics_df = eval_results["metrics_summary"]
    best_model = eval_results["best_model_name"]

    print("\n" + "=" * 80)
    print("                        MODEL PERFORMANCE COMPARISON")
    print("=" * 80)
    print(metrics_df.to_string(index=False))
    print("=" * 80)
    print(f"Optimal Performing Model (Lowest RMSE): {best_model}")

    # 5. Next Day Out-of-Sample Forecasting
    print(f"\n[Step 5/5] Generating Next-Day Stock Price Forecast...")
    forecast_df = forecast_next_day(df_engineered, dataset, eval_results["model_results"])
    print(forecast_df.to_string(index=False))
    print("=" * 80)

    # Save reports and figures
    if save_reports:
        os.makedirs("reports", exist_ok=True)
        metrics_csv = f"reports/{ticker}_model_comparison.csv"
        metrics_df.to_csv(metrics_csv, index=False)
        forecast_csv = f"reports/{ticker}_next_day_forecast.csv"
        forecast_df.to_csv(forecast_csv, index=False)

        # Plot 1: Actual vs Predicted Test Set Comparison
        plt.figure(figsize=(14, 6))
        test_dates = dataset["test_dates"]
        actual_test = dataset["y_test_actual"]

        plt.plot(test_dates, actual_test, label="Actual Price", color="black", linewidth=2.5, alpha=0.9)
        colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
        for idx, (m_name, res) in enumerate(eval_results["model_results"].items()):
            c = colors[idx % len(colors)]
            plt.plot(test_dates, res["pred_close"], label=f"{m_name} (R²={res['metrics']['R2']:.3f})", linestyle="--", linewidth=1.8, color=c)

        plt.title(f"{ticker} - Actual vs Predicted Test Stock Prices", fontsize=14, fontweight="bold")
        plt.xlabel("Date", fontsize=12)
        plt.ylabel("Price ($)", fontsize=12)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend(loc="upper left")
        plt.tight_layout()
        plot_pred_path = f"reports/{ticker}_predictions_comparison.png"
        plt.savefig(plot_pred_path, dpi=300)
        plt.close()

        # Plot 2: Metrics Bar Chart Comparison
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        sns.barplot(data=metrics_df, x="Model", y="MAE ($)", ax=axes[0], palette="Blues_d", hue="Model", legend=False)
        axes[0].set_title("Mean Absolute Error (Lower is better)", fontweight="bold")
        axes[0].tick_params(axis='x', rotation=25)

        sns.barplot(data=metrics_df, x="Model", y="RMSE ($)", ax=axes[1], palette="Oranges_d", hue="Model", legend=False)
        axes[1].set_title("Root Mean Squared Error (Lower is better)", fontweight="bold")
        axes[1].tick_params(axis='x', rotation=25)

        sns.barplot(data=metrics_df, x="Model", y="R² Score", ax=axes[2], palette="Greens_d", hue="Model", legend=False)
        axes[2].set_title("R² Score (Closer to 1.0 is better)", fontweight="bold")
        axes[2].tick_params(axis='x', rotation=25)

        plt.suptitle(f"Model Performance Metrics Benchmark ({ticker})", fontsize=15, fontweight="bold")
        plt.tight_layout()
        plot_metrics_path = f"reports/{ticker}_metrics_benchmark.png"
        plt.savefig(plot_metrics_path, dpi=300)
        plt.close()

        print(f"\n[Saved Reports]")
        print(f"  • Comparison Table CSV : {metrics_csv}")
        print(f"  • Forecast Table CSV   : {forecast_csv}")
        print(f"  • Prediction Plot PNG  : {plot_pred_path}")
        print(f"  • Metrics Benchmark PNG: {plot_metrics_path}")

    print("\n✓ Project execution complete. Ready for Demo and Viva!\n")
    return eval_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stock Price Prediction ML Pipeline")
    parser.add_argument("--ticker", type=str, default="AAPL", help="Stock ticker symbol (e.g. AAPL, MSFT, GOOGL, TSLA, NVDA)")
    parser.add_argument("--period", type=str, default="2y", help="Data historical period (e.g. 1y, 2y, 5y)")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test set split fraction (default 0.2 = 20%)")
    args = parser.parse_args()

    run_pipeline(ticker=args.ticker, period=args.period, test_size=args.test_size)
