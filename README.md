# NEPSE Stock Price Prediction & Analysis Dashboard

A machine learning web application that predicts next-day closing prices for the top 5 stocks on the Nepal Stock Exchange (NEPSE) using LSTM deep learning and traditional ML models. Built with real Nepali market data, the app provides live price prediction, technical analysis, and a Buy/Sell/Hold signal — all in an interactive Streamlit dashboard.

---

## Project Overview

Nepal's stock market (NEPSE) is underexplored in the ML/data science space. This project applies time-series forecasting techniques — commonly used in global markets — directly to NEPSE data, making it one of the few open-source ML projects focused on Nepali stock prediction.

The app fetches live OHLCV data from the ShareSansar public API, engineers 15 technical indicators, and runs predictions through four trained models in real time.

---

## Data

| Property | Details |
|---|---|
| **Source** | [ShareSansarScraper](https://github.com/OmitNomis/ShareSansarScraper) by [@OmitNomis](https://github.com/OmitNomis) — used under MIT License |
| **Data Provider** | [ShareSansar Nepal](https://www.sharesansar.com) |
| **Coverage** | March 2024 – Present (updates daily) |
| **Raw rows per stock** | ~861 trading days |
| **After feature engineering** | 847 rows per stock |
| **Train / Test split** | 80% train / 20% test (time-based, no shuffle) |
| **LSTM sequence length** | 60 trading days |
| **LSTM training sequences** | 629 per stock |

### Stocks Covered

| Symbol | Company | Sector |
|---|---|---|
| NABIL | Nabil Bank Limited | Commercial Bank |
| NICA | NIC Asia Bank Limited | Commercial Bank |
| GBIME | Global IME Bank Limited | Commercial Bank |
| SCB | Standard Chartered Bank Nepal | Commercial Bank |
| SHIVM | Shivam Cements Limited | Manufacturing |

---

## Feature Engineering

15 technical indicators engineered from raw OHLCV data — all lagged by 1 day to prevent data leakage:

| Feature | Description |
|---|---|
| Open-Close | Difference between open and close price |
| High-Low | Daily trading range |
| Percent Change | Daily return percentage |
| 5 Day MA | 5-day simple moving average |
| 10 Day MA | 10-day simple moving average |
| EMA_10 | 10-day exponential moving average |
| EMA_20 | 20-day exponential moving average |
| Volatility | 10-day rolling standard deviation of High |
| RSI | 14-period Relative Strength Index |
| Close_lag1 | Previous day closing price |
| Close_lag2 | Two days prior closing price |
| Open | Raw open price |
| High | Raw high price |
| Low | Raw low price |
| Volume | Daily trading volume |

---

## Models

### Architecture

| Model | Type | Details |
|---|---|---|
| Linear Regression | Traditional ML | Baseline model |
| Random Forest | Ensemble ML | 200 estimators |
| XGBoost | Gradient Boosting | 200 estimators, lr=0.05, depth=5 |
| LSTM | Deep Learning | 2-layer (100→50 units), Dropout 0.2, EarlyStopping |

### LSTM Architecture
```
LSTM(100, return_sequences=True)
Dropout(0.2)
LSTM(50)
Dropout(0.2)
Dense(1)
Optimizer: Adam | Loss: MSE | EarlyStopping: patience=5 | Max epochs: 50
```

---

## Model Performance

### NABIL — Nabil Bank Limited
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 3.09 | 2.01 | 0.9578 |
| Random Forest | 3.68 | 2.32 | 0.9399 |
| XGBoost | 3.52 | 2.41 | 0.9452 |
| LSTM | 6.99 | 4.66 | 0.7437 |

### NICA — NIC Asia Bank Limited
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 3.47 | 2.74 | 0.9655 |
| Random Forest | 4.22 | 3.46 | 0.9489 |
| XGBoost | 4.05 | 3.19 | 0.9530 |
| LSTM | 6.80 | 4.90 | 0.8725 |

### GBIME — Global IME Bank Limited
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 2.30 | 1.50 | 0.9095 |
| Random Forest | 3.05 | 2.10 | 0.8404 |
| XGBoost | 2.82 | 1.99 | 0.8640 |
| LSTM | 4.31 | 2.88 | 0.6772 |

### SCB — Standard Chartered Bank Nepal
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 4.54 | 3.15 | 0.8503 |
| Random Forest | 4.98 | 3.41 | 0.8193 |
| XGBoost | 5.15 | 3.61 | 0.8074 |
| LSTM | 9.43 | 6.71 | 0.2769 |

### SHIVM — Shivam Cements Limited
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 5.64 | 4.23 | 0.9642 |
| Random Forest | 13.27 | 10.64 | 0.8014 |
| XGBoost | 17.65 | 14.65 | 0.6486 |
| LSTM | 26.23 | 22.43 | 0.1940 |

### Key Observations
- Linear Regression consistently outperformed LSTM across all stocks — expected with ~847 rows of data. LSTM needs significantly more historical data to leverage its sequential learning advantage
- NABIL, NICA and GBIME (banking stocks) showed strongest overall performance across all models
- SCB and SHIVM were harder to predict — lower liquidity and higher price volatility
- LSTM performed best on NICA (R² 0.8725) among all stocks

---

## App Features

- **Candlestick chart** with 5D MA, 10D MA, EMA20 overlays
- **Volume bar chart** (green = bullish day, red = bearish day)
- **Live metrics** — current price, 52W high/low, RSI, avg volume
- **LSTM next-day price prediction**
- **Buy / Sell / Hold signal** based on 4 combined factors:
  - LSTM price prediction vs current price
  - Price vs EMA20 (trend direction)
  - RSI (overbought/oversold zones)
  - News sentiment score
- **RSI chart** with overbought (70) and oversold (30) reference lines
- **Adjustable chart history** (30–200 days)
- **Stock selector** — switch between all 5 stocks instantly

---

##  Run Locally

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/nepse-stock-predictor
cd nepse-stock-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train models (skip if using saved models)
```bash
python train.py
```
Creates `models/` and `scalers/` folders. Takes ~10–15 minutes.

### 4. Run the app
```bash
streamlit run app.py
```

---

## Project Structure

```
nepse-stock-predictor/
├── app.py                    # Streamlit web app
├── train.py                  # Model training pipeline
├── README.md
├── requirements.txt
├── .gitignore
├── models/
│   ├── NABIL_LSTM_model.h5
│   ├── NICA_LSTM_model.h5
│   ├── GBIME_LSTM_model.h5
│   ├── SCB_LSTM_model.h5
│   └── SHIVM_LSTM_model.h5
├── scalers/
│   ├── NABIL_scaler.pkl
│   ├── NICA_scaler.pkl
│   ├── GBIME_scaler.pkl
│   ├── SCB_scaler.pkl
│   └── SHIVM_scaler.pkl
└── images/
    ├── NABIL_comparison.png
    ├── NICA_comparison.png
    ├── GBIME_comparison.png
    ├── SCB_comparison.png
    └── SHIVM_comparison.png  # Model vs actual comparison plots
```

---

## Tech Stack

| Category | Tools |
|---|---|
| Deep Learning | TensorFlow, Keras |
| ML Models | Scikit-learn, XGBoost |
| Web App | Streamlit |
| Visualization | Plotly |
| Data Processing | Pandas, NumPy |
| Serialization | Joblib |
| Scraping | BeautifulSoup, Requests |

---

##  Credits

- **Stock data**: [ShareSansarScraper](https://github.com/OmitNomis/ShareSansarScraper) by [@OmitNomis](https://github.com/OmitNomis) — MIT License
- **Data provider**: [ShareSansar Nepal](https://www.sharesansar.com)

---

---

##  Author

**Arati Khatri** 