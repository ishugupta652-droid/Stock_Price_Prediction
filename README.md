# Stock-Price-Prediction
Hybrid ARIMA-LSTM pipeline for stock price forecasting - combines classical time-series modeling with deep learning on residuals for improved accuracy.
# Hybrid ARIMA-LSTM Stock Price Forecasting

A hybrid time-series forecasting pipeline that combines classical statistical modeling (ARIMA/SARIMA) with deep learning (LSTM) to predict equity prices. Built and tested on 10 years of historical data for Reliance Industries and NIFTY50.

## Overview

Stock prices contain both **linear trends** (which classical statistical models capture well) and **nonlinear volatility patterns** (which they often miss). This project addresses that gap by:

1. Fitting an ARIMA model to capture the linear, trend-driven component of the price series
2. Training an LSTM network on the ARIMA model's **residuals** — the leftover error the linear model couldn't explain — to capture nonlinear dependencies
3. Combining both predictions into a final weighted forecast

## Pipeline

**1. Data Collection**
- Historical price data pulled via `yfinance` for Reliance and NIFTY50 (10-year window)
- 80-20 train-test split

**2. Stationarity & Diagnostics**
- Augmented Dickey-Fuller (ADF) test to check stationarity
- Seasonal differencing (lag=12) applied where the series was non-stationary
- ACF/PACF plots used to guide ARIMA parameter selection

**3. ARIMA Modeling**
- `ARIMA(order=(1,1,9))` fit on the price series
- Residuals extracted for downstream LSTM modeling

**4. LSTM on Residuals**
- Data scaled with `MinMaxScaler`
- Lagged sequences (lag=3) constructed as LSTM input
- 2-layer stacked LSTM (200 units each) with Dropout (0.2) regularization
- Trained for 50 epochs, batch size 16

**5. Ensemble Forecasting**
- Final prediction computed as a weighted combination of ARIMA and LSTM outputs
- Weights tuned empirically; the LSTM component dominates the final forecast, indicating most of the predictive signal lies in the nonlinear residual patterns rather than the linear ARIMA baseline

**6. Evaluation**
- RMSE and MAPE computed on held-out test data

## Tech Stack

`Python` · `pandas` · `NumPy` · `statsmodels` (ARIMA/SARIMA, ADF test, ACF/PACF) · `scikit-learn` (MinMaxScaler, metrics) · `TensorFlow/Keras` (LSTM) · `yfinance` · `Matplotlib`

## Results

| Stock | RMSE | MAPE |
|-------|------|------|
| Reliance | ~68 | ~4% |
| TCS | ~131 | ~4% |

## Usage

```bash
pip install numpy pandas matplotlib yfinance statsmodels scikit-learn tensorflow
python ARIMA+LSTM.py
```

## Future Work

- Extend to multi-stock, multi-sector portfolios
- Incorporate exogenous features (news sentiment, macroeconomic indicators)
- Experiment with attention-based sequence models as an alternative to LSTM
