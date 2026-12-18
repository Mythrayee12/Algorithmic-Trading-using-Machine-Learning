"""
Comparative Analysis of Machine Learning Models for Stock Price Prediction
Academic Dashboard for Time-Series Regression & Technical Analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from src.model_pipeline import (
    fetch_stock_data,
    compute_technical_indicators,
    prepare_datasets,
    train_and_evaluate_all,
    forecast_next_day,
    POPULAR_TICKERS,
    FEATURE_COLUMNS
)

# Page configuration
st.set_page_config(
    page_title="Stock Price Prediction ML Framework",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional academic styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
    }
    .sub-title {
        font-size: 1.0rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .status-bullish {
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
        padding: 4px 12px;
        border-radius: 4px;
        font-weight: 600;
        display: inline-block;
    }
    .status-bearish {
        background-color: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
        padding: 4px 12px;
        border-radius: 4px;
        font-weight: 600;
        display: inline-block;
    }
    .status-neutral {
        background-color: #F8FAFC;
        color: #334155;
        border: 1px solid #CBD5E1;
        padding: 4px 12px;
        border-radius: 4px;
        font-weight: 600;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)


# Sidebar Configuration
st.sidebar.title("Model Configuration")
st.sidebar.markdown("Specify dataset parameters and select model architectures.")

# 1. Stock Selection
ticker_option = st.sidebar.selectbox(
    "Asset Identifier (Ticker)",
    options=list(POPULAR_TICKERS.keys()) + ["Custom"],
    index=0,
    format_func=lambda x: f"{x} - {POPULAR_TICKERS.get(x, 'Custom Asset')}"
)

if ticker_option == "Custom":
    ticker = st.sidebar.text_input("Enter Ticker Symbol (e.g. MSFT, TSLA, INFY.NS)", value="AAPL").upper().strip()
else:
    ticker = ticker_option

# 2. Historical Period
period = st.sidebar.selectbox(
    "Sample Window",
    options=["1y", "2y", "3y", "5y"],
    index=1
)

# 3. Train-Test Split Ratio
test_split = st.sidebar.slider(
    "Chronological Test Split",
    min_value=0.15,
    max_value=0.35,
    value=0.20,
    step=0.05,
    format="%.2f"
)

# 4. Model Selection
available_models = [
    "Linear Regression",
    "Random Forest",
    "Support Vector Regressor (SVR)",
    "Gradient Boosting"
]
selected_models = st.sidebar.multiselect(
    "Select Model Architectures",
    options=available_models,
    default=["Linear Regression", "Random Forest", "Support Vector Regressor (SVR)"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Methodology Summary:**")
st.sidebar.markdown("""
- **Data Source:** Daily OHLCV Price Action
- **Feature Set:** 23 Technical & Momentum Indicators
- **Splitting Strategy:** Temporal Order Preserved (No Shuffling)
- **Target Formulation:** Stationary First Difference
""")


# Guard: Ensure at least one model is selected to prevent tracebacks
if not selected_models:
    st.markdown('<div class="main-title">Comparative Analysis of Machine Learning Models for Stock Price Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Empirical evaluation of linear, ensemble, and kernel regression architectures on financial time series.</div>', unsafe_allow_html=True)
    st.warning("No machine learning models selected. Please select at least one model architecture from the sidebar to perform training and evaluation.")
    st.stop()


# Data Ingestion and Model Pipeline Execution
@st.cache_data(ttl=3600)
def load_and_process_data(stock_ticker, hist_period):
    raw_df = fetch_stock_data(stock_ticker, period=hist_period)
    eng_df = compute_technical_indicators(raw_df)
    return raw_df, eng_df


try:
    with st.spinner(f"Ingesting historical data and generating indicators for {ticker}..."):
        raw_df, df_eng = load_and_process_data(ticker, period)
        dataset = prepare_datasets(df_eng, test_size=test_split)
        eval_results = train_and_evaluate_all(dataset, selected_model_names=selected_models)
        forecast_df = forecast_next_day(df_eng, dataset, eval_results["model_results"])

    metrics_df = eval_results["metrics_summary"]
    best_model_name = eval_results["best_model_name"]
    best_r2 = metrics_df[metrics_df["Model"] == best_model_name]["R² Score"].values[0]
    best_rmse = metrics_df[metrics_df["Model"] == best_model_name]["RMSE ($)"].values[0]

    # Executive Header
    st.markdown('<div class="main-title">Comparative Analysis of Machine Learning Models for Stock Price Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="sub-title">Asset: <b>{ticker}</b> ({POPULAR_TICKERS.get(ticker, "Custom Asset")}) | '
        f'Observation Period: {raw_df.index[0].strftime("%B %d, %Y")} – {raw_df.index[-1].strftime("%B %d, %Y")} | '
        f'Sample Size: {len(df_eng)} Trading Days</div>',
        unsafe_allow_html=True
    )

    # Top KPI Metrics Row
    latest_close = float(raw_df["Close"].iloc[-1])
    prev_close = float(raw_df["Close"].iloc[-2]) if len(raw_df) > 1 else latest_close
    price_change = latest_close - prev_close
    pct_change = (price_change / prev_close) * 100.0

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    with kpi1:
        st.metric("Latest Close Price", f"${latest_close:,.2f}", f"{price_change:+,.2f} ({pct_change:+.2f}%)")
    with kpi2:
        st.metric("52-Week Maximum", f"${raw_df['High'].iloc[-252:].max():,.2f}")
    with kpi3:
        st.metric("52-Week Minimum", f"${raw_df['Low'].iloc[-252:].min():,.2f}")
    with kpi4:
        st.metric("Optimal Model (RMSE)", best_model_name)
    with kpi5:
        st.metric("Optimal Model R² Score", f"{best_r2:.4f}", f"RMSE: ${best_rmse:.2f}")

    st.markdown("---")

    # Primary Analysis Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Market Data & Technical Indicators",
        "Model Predictions & Residual Analysis",
        "Performance Evaluation & Leaderboard",
        "Out-of-Sample Price Forecast",
        "Methodology & Theoretical Framework"
    ])

    # TAB 1: Market Data & Technical Indicators
    with tab1:
        st.subheader("Historical Price Series and Technical Indicators")
        
        # Interactive Candlestick and Technical Overlays
        fig_candle = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            subplot_titles=("Price Action with Moving Averages and Bollinger Bands", "Daily Trading Volume", "14-Day Relative Strength Index (RSI)"),
            row_heights=[0.6, 0.2, 0.2]
        )

        # Candlestick
        fig_candle.add_trace(
            go.Candlestick(
                x=df_eng.index,
                open=df_eng["Open"],
                high=df_eng["High"],
                low=df_eng["Low"],
                close=df_eng["Close"],
                name="OHLC Price"
            ),
            row=1, col=1
        )

        # Moving Averages & Bands
        fig_candle.add_trace(go.Scatter(x=df_eng.index, y=df_eng["SMA_20"], name="SMA 20", line=dict(color="#2563EB", width=1.5)), row=1, col=1)
        fig_candle.add_trace(go.Scatter(x=df_eng.index, y=df_eng["SMA_50"], name="SMA 50", line=dict(color="#7C3AED", width=1.5)), row=1, col=1)
        fig_candle.add_trace(go.Scatter(x=df_eng.index, y=df_eng["BB_Upper"], name="BB Upper (2σ)", line=dict(color="#94A3B8", dash="dash", width=1)), row=1, col=1)
        fig_candle.add_trace(go.Scatter(x=df_eng.index, y=df_eng["BB_Lower"], name="BB Lower (2σ)", line=dict(color="#94A3B8", dash="dash", width=1), fill="tonexty", fillcolor="rgba(148, 163, 184, 0.1)"), row=1, col=1)

        # Volume
        volume_colors = ["#059669" if c >= o else "#DC2626" for c, o in zip(df_eng["Close"], df_eng["Open"])]
        fig_candle.add_trace(
            go.Bar(x=df_eng.index, y=df_eng["Volume"], name="Volume", marker_color=volume_colors),
            row=2, col=1
        )

        # RSI
        fig_candle.add_trace(
            go.Scatter(x=df_eng.index, y=df_eng["RSI_14"], name="RSI (14)", line=dict(color="#0284C7", width=1.5)),
            row=3, col=1
        )
        fig_candle.add_hline(y=70, line_dash="dot", line_color="#DC2626", row=3, col=1, annotation_text="Overbought Threshold (70)")
        fig_candle.add_hline(y=30, line_dash="dot", line_color="#059669", row=3, col=1, annotation_text="Oversold Threshold (30)")

        fig_candle.update_layout(
            height=700,
            xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=40, r=40, t=60, b=40)
        )
        st.plotly_chart(fig_candle, use_container_width=True)

        with st.expander("Engineered Dataset Matrix"):
            st.dataframe(df_eng.tail(50), use_container_width=True)
            st.download_button(
                label="Export Processed Dataset (CSV)",
                data=df_eng.to_csv().encode("utf-8"),
                file_name=f"{ticker}_processed_features.csv",
                mime="text/csv"
            )

    # TAB 2: Model Predictions & Residual Analysis
    with tab2:
        st.subheader("Out-of-Sample Predictions vs. Ground Truth")
        st.markdown(
            f"Evaluation conducted on strictly out-of-sample chronological test set: "
            f"**{len(dataset['X_test'])} trading days** ({dataset['test_dates'][0].strftime('%Y-%m-%d')} to {dataset['test_dates'][-1].strftime('%Y-%m-%d')})."
        )

        # Prediction Comparison Plot
        fig_pred = go.Figure()
        test_dates = dataset["test_dates"]
        actual_prices = dataset["y_test_actual"]

        fig_pred.add_trace(go.Scatter(
            x=test_dates,
            y=actual_prices,
            mode="lines",
            name="Ground Truth (Actual Price)",
            line=dict(color="#0F172A", width=3)
        ))

        palette = ["#2563EB", "#059669", "#D97706", "#DC2626"]
        for idx, (m_name, res) in enumerate(eval_results["model_results"].items()):
            color = palette[idx % len(palette)]
            r2_val = res["metrics"]["R2"]
            fig_pred.add_trace(go.Scatter(
                x=test_dates,
                y=res["pred_close"],
                mode="lines",
                name=f"{m_name} (R² = {r2_val:.3f})",
                line=dict(color=color, width=2, dash="dash")
            ))

        fig_pred.update_layout(
            title=f"{ticker} – Test Set Actual vs. Predicted Closing Prices",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            height=500,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_pred, use_container_width=True)

        # Residual Error Analysis
        st.subheader("Residual Error Analysis (e_t = y_t - y_hat_t)")
        col_res1, col_res2 = st.columns(2)

        with col_res1:
            fig_res_time = go.Figure()
            for idx, (m_name, res) in enumerate(eval_results["model_results"].items()):
                color = palette[idx % len(palette)]
                fig_res_time.add_trace(go.Scatter(
                    x=test_dates,
                    y=res["residuals"],
                    mode="lines",
                    name=m_name,
                    line=dict(color=color, width=1.5)
                ))
            fig_res_time.add_hline(y=0, line_dash="solid", line_color="#0F172A")
            fig_res_time.update_layout(
                title="Residual Errors Over Test Timeline",
                xaxis_title="Date",
                yaxis_title="Error ($)",
                height=350
            )
            st.plotly_chart(fig_res_time, use_container_width=True)

        with col_res2:
            fig_res_hist = go.Figure()
            for idx, (m_name, res) in enumerate(eval_results["model_results"].items()):
                color = palette[idx % len(palette)]
                fig_res_hist.add_trace(go.Histogram(
                    x=res["residuals"],
                    name=m_name,
                    opacity=0.6,
                    marker_color=color,
                    nbinsx=25
                ))
            fig_res_hist.update_layout(
                title="Residual Frequency Distribution",
                xaxis_title="Residual Error ($)",
                yaxis_title="Frequency",
                barmode="overlay",
                height=350
            )
            st.plotly_chart(fig_res_hist, use_container_width=True)

        # Feature Importance Analysis
        if "feature_importance" in eval_results["model_results"].get("Random Forest", {}):
            st.subheader("Feature Importance Distribution (Random Forest)")
            fi_series = eval_results["model_results"]["Random Forest"]["feature_importance"].head(10)
            fig_fi = px.bar(
                x=fi_series.values,
                y=fi_series.index,
                orientation="h",
                labels={"x": "Normalized Gini Importance", "y": "Feature"},
                title="Top 10 Features by Predictive Contribution",
                color=fi_series.values,
                color_continuous_scale="Blues"
            )
            fig_fi.update_layout(height=350, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_fi, use_container_width=True)

    # TAB 3: Model Comparison & Evaluation
    with tab3:
        st.subheader("Quantitative Evaluation and Architecture Benchmark")
        st.markdown("""
        Model performance is assessed across standard econometric and machine learning regression metrics:
        - **Mean Absolute Error (MAE):** Quantifies average magnitude of absolute dollar deviations.
        - **Root Mean Squared Error (RMSE):** Penalizes larger deviation outliers quadratically.
        - **Coefficient of Determination (R²):** Proportional variance explained relative to baseline mean predictor.
        - **Mean Absolute Percentage Error (MAPE):** Scale-invariant percentage deviation.
        """)

        st.info(f"Top Performing Architecture: **{best_model_name}** achieved lowest RMSE of **${best_rmse:.2f}** and an R² score of **{best_r2:.4f}**.")
        st.dataframe(metrics_df, use_container_width=True)

        # Comparative Bar Charts
        bcol1, bcol2, bcol3 = st.columns(3)
        with bcol1:
            fig_mae = px.bar(
                metrics_df, x="Model", y="MAE ($)",
                color="Model",
                title="Mean Absolute Error (Lower is better)",
                text_auto=".2f"
            )
            fig_mae.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig_mae, use_container_width=True)

        with bcol2:
            fig_rmse = px.bar(
                metrics_df, x="Model", y="RMSE ($)",
                color="Model",
                title="Root Mean Squared Error (Lower is better)",
                text_auto=".2f"
            )
            fig_rmse.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig_rmse, use_container_width=True)

        with bcol3:
            fig_r2 = px.bar(
                metrics_df, x="Model", y="R² Score",
                color="Model",
                title="R² Score (Closer to 1.0 is better)",
                text_auto=".4f"
            )
            fig_r2.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig_r2, use_container_width=True)

        # Mathematical Definitions
        st.markdown("### Mathematical Formulations of Metrics")
        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            st.markdown(r"""
            **Mean Absolute Error (MAE):**
            $$MAE = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$
            Linear error penalty representing expected absolute dollar deviation.
            """)
        with m_col2:
            st.markdown(r"""
            **Root Mean Squared Error (RMSE):**
            $$RMSE = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$
            Convex quadratic penalty sensitive to tail prediction errors.
            """)
        with m_col3:
            st.markdown(r"""
            **Coefficient of Determination (R²):**
            $$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$
            Explained variance proportion against the unconditional sample mean.
            """)

    # TAB 4: Out-of-Sample Price Forecast
    with tab4:
        st.subheader("One-Step-Ahead Out-of-Sample Forecast")
        st.markdown(f"Forecasting next-period closing price from latest reference close of **${latest_close:,.2f}**:")

        f_col1, f_col2 = st.columns([1.4, 1])
        with f_col1:
            st.dataframe(forecast_df, use_container_width=True)
            
            bulls = sum(1 for s in forecast_df["Market Signal"] if "Bullish" in s)
            bears = len(forecast_df) - bulls
            if bulls > bears:
                st.markdown(f'<div class="status-bullish">Consensus Direction: Bullish ({bulls}/{len(forecast_df)} models indicate positive return)</div>', unsafe_allow_html=True)
            elif bears > bulls:
                st.markdown(f'<div class="status-bearish">Consensus Direction: Bearish ({bears}/{len(forecast_df)} models indicate negative return)</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="status-neutral">Consensus Direction: Neutral (Models evenly divided)</div>', unsafe_allow_html=True)

        with f_col2:
            fig_fc = px.bar(
                forecast_df,
                x="Model",
                y="Expected Return (%)",
                color="Market Signal",
                color_discrete_map={"Bullish": "#059669", "Bearish": "#DC2626"},
                title="Projected Next-Day Return by Architecture (%)",
                text_auto=".2f"
            )
            fig_fc.update_layout(height=320)
            st.plotly_chart(fig_fc, use_container_width=True)

    # TAB 5: Methodology & Theoretical Framework
    with tab5:
        st.subheader("Methodology and Theoretical Reference")
        
        st.markdown(r"""
        ### 1. The Non-Stationarity Challenge in Financial Time Series
        Raw equity prices exhibit non-stationary stochastic drift:
        $$P_t = P_0 + \sum_{k=1}^t \epsilon_k$$
        
        Tree-based regressors (e.g. Random Forest, Gradient Boosting) compute output as the piecewise constant mean of terminal leaf partitions:
        $$\hat{f}(x) = \sum_{m=1}^M c_m I(x \in R_m)$$
        Consequently, tree architectures cannot extrapolate beyond the extrema of the training target distribution:
        $$\hat{y} \in [\min(y_{\text{train}}), \max(y_{\text{train}})]$$

        **Methodological Solution:**
        The target is transformed into a stationary first difference:
        $$\Delta Close_t = Close_{t+1} - Close_t$$
        Models are trained to estimate $\Delta \hat{Close}_t$, and price levels are reconstructed analytically:
        $$\hat{Close}_{t+1} = Close_t + \Delta \hat{Close}_t$$
        This guarantees bounded target variance and enables accurate extrapolation across trending regimes.

        ---

        ### 2. Preventing Lookahead Bias and Data Leakage
        - **Temporal Train-Test Split:** In contrast to cross-sectional machine learning where independent identically distributed (i.i.d.) observations permit random shuffling, financial time series exhibit high autocorrelation. Shuffling creates lookahead bias by exposing future price information to prior historical training steps. A strict chronological cutoff is maintained.
        - **Normalization Isolation:** The feature scaling transformation (`StandardScaler`) is parameterised strictly on the training partition:
          $$\mu_{\text{train}} = \frac{1}{N_{\text{tr}}} \sum X_{\text{train}}, \quad \sigma_{\text{train}} = \sqrt{\frac{1}{N_{\text{tr}}} \sum (X_{\text{train}} - \mu_{\text{train}})^2}$$
          The test partition is transformed using solely $\mu_{\text{train}}$ and $\sigma_{\text{train}}$, ensuring complete out-of-sample integrity.

        ---

        ### 3. Overview of Model Architectures

        #### Linear Regression (Ordinary Least Squares)
        Assumes linear conditional expectation:
        $$y = X\beta + \epsilon, \quad \hat{\beta} = (X^T X)^{-1} X^T y$$
        Serves as an interpretable baseline capturing fundamental linear momentum relationships.

        #### Random Forest Regressor
        An ensemble bagging architecture of $B=100$ decorrelated decision trees. Variance is mitigated via bootstrap aggregation and random subspace feature selection:
        $$\hat{f}_{\text{RF}}(x) = \frac{1}{B} \sum_{b=1}^B T_b(x)$$
        Robust to multi-collinearity and captures non-linear feature interactions without structural assumptions.

        #### Support Vector Regression (SVR)
        Optimizes an $\epsilon$-insensitive loss function within a high-dimensional reproducing kernel Hilbert space (RKHS) using a Radial Basis Function (RBF) kernel:
        $$K(x, x') = \exp(-\gamma \|x - x'\|^2)$$
        Minimizes:
        $$\min_{w, b, \xi, \xi^*} \frac{1}{2}\|w\|^2 + C \sum_{i=1}^n (\xi_i + \xi_i^*)$$
        Ignores minor errors within margin $\pm \epsilon$, establishing resistance to transient market noise.

        #### Gradient Boosting Regressor
        Constructs additive models sequentially by fitting successive weak learners to the negative gradient (pseudo-residuals) of the loss function:
        $$F_m(x) = F_{m-1}(x) + \nu \cdot h_m(x)$$
        Where $\nu \in (0, 1]$ represents the learning rate shrinkage parameter.
        """)

except Exception as ex:
    st.error(f"Execution Error: {ex}")
    st.exception(ex)
