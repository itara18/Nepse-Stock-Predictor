import streamlit as st
import requests
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
from tensorflow.keras.models import load_model
from bs4 import BeautifulSoup
import warnings
warnings.filterwarnings('ignore')

# CONFIG
st.set_page_config(
    page_title="NEPSE Stock Predictor",
    page_icon="",
    layout="wide"
)

SYMBOLS = ['NABIL', 'NICA', 'GBIME', 'SCB', 'SHIVM']
SEQ_LENGTH = 60
FEATURES = [
    'Open', 'High', 'Low', 'Volume', 'Open-Close', 'High-Low',
    'Percent Change', '5 Day MA', '10 Day MA', 'EMA_10', 'EMA_20',
    'Volatility', 'RSI', 'Close_lag1', 'Close_lag2'
]

SYMBOL_NAMES = {
    'NABIL': 'Nabil Bank Limited',
    'NICA':  'NIC Asia Bank Limited',
    'GBIME': 'Global IME Bank Limited',
    'SCB':   'Standard Chartered Bank Nepal',
    'SHIVM': 'Shivam Cements Limited'
}


# DATA
@st.cache_data(ttl=3600)
def get_nepse_data(symbol):
    url = f"https://omitnomis.github.io/ShareSansarScraper/api/history/{symbol}.json"
    r = requests.get(url)
    data = r.json()
    df = pd.DataFrame(data['rows'], columns=data['cols'])
    df = df.rename(columns={
        'd': 'Date', 'o': 'Open', 'h': 'High',
        'l': 'Low',  'c': 'Close', 'vol': 'Volume'
    })
    df['Date'] = pd.to_datetime(df['Date'])
    df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
    df = df.sort_values('Date').reset_index(drop=True)
    df.dropna(inplace=True)
    return df


def add_features(df):
    df = df.copy()
    df['Open-Close']     = (df['Open'] - df['Close']).shift(1)
    df['High-Low']       = (df['High'] - df['Low']).shift(1)
    df['Percent Change'] = df['Close'].pct_change().shift(1)
    df['5 Day MA']       = df['Close'].rolling(5).mean().shift(1)
    df['10 Day MA']      = df['Close'].rolling(10).mean().shift(1)
    df['EMA_10']         = df['Close'].ewm(span=10, adjust=False).mean().shift(1)
    df['EMA_20']         = df['Close'].ewm(span=20, adjust=False).mean().shift(1)
    df['Volatility']     = df['High'].rolling(10).std().shift(1)
    delta = df['Close'].diff()
    gain  = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
    RS    = gain / loss
    df['RSI']        = (100 - (100 / (1 + RS))).shift(1)
    df['Close_lag1'] = df['Close'].shift(1)
    df['Close_lag2'] = df['Close'].shift(2)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# NEWS SENTIMENT
@st.cache_data(ttl=1800)
def get_news_sentiment(symbol):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        # sharesansar has a direct news endpoint
        url = f"https://www.sharesansar.com/api/company/news?symbol={symbol}&page=1"
        r = requests.get(url, headers=headers, timeout=10)
        
        if r.status_code == 200:
            try:
                data = r.json()
                headlines = [item.get('title', '') for item in data.get('data', [])
                             if item.get('title') and len(item.get('title', '')) > 20][:8]
            except:
                headlines = []
        else:
            headlines = []

        if not headlines:
            # fallback — merolagani news
            url2 = f"https://merolagani.com/NewsList.aspx?symbol={symbol}"
            r2 = requests.get(url2, headers=headers, timeout=10)
            soup = BeautifulSoup(r2.text, 'html.parser')
            headlines = []
            for a in soup.find_all('a', class_=lambda c: c and 'news' in str(c).lower()):
                text = a.get_text(strip=True)
                if len(text) > 30:
                    headlines.append(text)
            headlines = list(dict.fromkeys(headlines))[:8]

        if not headlines:
            return [{'headline': 'No recent news found', 
                     'sentiment': 'Neutral', 'score': 0}], 0, "Neutral"

        positive_words = ['profit', 'growth', 'dividend', 'bonus', 'surge',
                          'increase', 'strong', 'record', 'high', 'gain',
                          'positive', 'rise', 'up', 'bullish', 'expansion']
        negative_words = ['loss', 'decline', 'fall', 'drop', 'weak', 'low',
                          'bearish', 'decrease', 'negative', 'down', 'concern',
                          'risk', 'penalty', 'fine', 'crisis']

        scores = []
        results = []
        for h in headlines:
            h_lower = h.lower()
            pos = sum(1 for w in positive_words if w in h_lower)
            neg = sum(1 for w in negative_words if w in h_lower)
            score = pos - neg
            scores.append(score)
            sentiment = "Positive" if score > 0 else (" Negative" if score < 0 else " Neutral")
            results.append({'headline': h[:120], 'sentiment': sentiment, 'score': score})

        avg = np.mean(scores) if scores else 0
        overall = "Positive" if avg > 0 else ("Negative" if avg < 0 else "Neutral")
        return results, avg, overall

    except Exception as e:
        return [{'headline': 'Could not load news', 
                 'sentiment': ' Neutral', 'score': 0}], 0, "Neutral"

# PREDICTION
def predict_next_day(symbol, df_feat):
    try:
        model  = load_model(f"models/{symbol}_LSTM_model.h5", compile=False)
        scaler = joblib.load(f"scalers/{symbol}_scaler.pkl")
    except Exception as e:
        st.error(f"Model/scaler not found for {symbol}. Run train.py first.\n{e}")
        return None, None

    all_data   = np.hstack([df_feat[FEATURES].values,
                            df_feat['Close'].values.reshape(-1, 1)])
    n_features = all_data.shape[1]
    scaled     = scaler.transform(all_data)

    if len(scaled) < SEQ_LENGTH:
        st.error("Not enough data for prediction.")
        return None, None

    X_live = scaled[-SEQ_LENGTH:, :-1]
    X_live = np.expand_dims(X_live, axis=0)

    pred_scaled = model.predict(X_live, verbose=0)[0, 0]

    full = np.zeros((1, n_features))
    full[0, -1] = pred_scaled
    predicted_price = scaler.inverse_transform(full)[0, -1]

    return predicted_price, scaler


def get_rsi_signal(df):
    rsi = df['RSI'].iloc[-1] if 'RSI' in df.columns else 50
    if rsi < 30:
        return "Oversold (RSI)", True
    elif rsi > 70:
        return "Overbought (RSI)", False
    return f"Neutral (RSI: {rsi:.1f})", None

st.title(" NEPSE Stock Predictor")
st.markdown("**Live predictions for top 5 NEPSE banking stocks using LSTM + ML models**")
st.markdown("---")

# sidebar
with st.sidebar:
    st.header("Settings")
    symbol = st.selectbox(
        "Select Stock",
        SYMBOLS,
        format_func=lambda x: f"{x} — {SYMBOL_NAMES[x]}"
    )
    chart_days = st.slider("Chart history (days)", 30, 200, 90)
    show_indicators = st.checkbox("Show technical indicators", value=True)
    st.markdown("---")
    st.caption("Data source: ShareSansar via GitHub Pages API")
    st.caption("Model: LSTM + Random Forest + XGBoost")

# load data
with st.spinner(f"Loading {symbol} data..."):
    df_raw  = get_nepse_data(symbol)
    df_feat = add_features(df_raw)

# top metrics 
current_price = df_raw['Close'].iloc[-1]
prev_price    = df_raw['Close'].iloc[-2]
change        = current_price - prev_price
change_pct    = (change / prev_price) * 100
high_52w      = df_raw['Close'].tail(252).max()
low_52w       = df_raw['Close'].tail(252).min()
avg_vol       = df_raw['Volume'].tail(20).mean()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Current Price",  f"NPR {current_price:,.1f}", f"{change:+.1f} ({change_pct:+.2f}%)")
col2.metric("52W High",       f"NPR {high_52w:,.1f}")
col3.metric("52W Low",        f"NPR {low_52w:,.1f}")
col4.metric("Avg Volume (20d)", f"{avg_vol:,.0f}")
rsi_val = df_feat['RSI'].iloc[-1]
col5.metric("RSI", f"{rsi_val:.1f}", "Oversold" if rsi_val < 30 else ("Overbought" if rsi_val > 70 else "Neutral"))

st.markdown("---")

# price chart 
st.subheader(f"{symbol} — {SYMBOL_NAMES[symbol]}")
df_chart = df_raw.tail(chart_days)

fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=df_chart['Date'],
    open=df_chart['Open'],
    high=df_chart['High'],
    low=df_chart['Low'],
    close=df_chart['Close'],
    name='Price'
))

if show_indicators:
    df_ind = df_feat.tail(chart_days)
    fig.add_trace(go.Scatter(x=df_ind['Date'] if 'Date' in df_ind.columns
                              else df_chart['Date'],
                              y=df_feat['5 Day MA'].tail(chart_days),
                              name='5D MA', line=dict(color='orange', width=1.5)))
    fig.add_trace(go.Scatter(x=df_chart['Date'],
                              y=df_feat['10 Day MA'].tail(chart_days),
                              name='10D MA', line=dict(color='blue', width=1.5)))
    fig.add_trace(go.Scatter(x=df_chart['Date'],
                              y=df_feat['EMA_20'].tail(chart_days),
                              name='EMA 20', line=dict(color='purple', width=1.5)))

fig.update_layout(
    xaxis_rangeslider_visible=False,
    height=450,
    template='plotly_white',
    legend=dict(orientation='h', yanchor='bottom', y=1.02)
)
st.plotly_chart(fig, use_container_width=True)

# volume bar 
fig_vol = go.Figure(go.Bar(
    x=df_chart['Date'], y=df_chart['Volume'],
    marker_color=['red' if c < o else 'green'
                  for c, o in zip(df_chart['Close'], df_chart['Open'])]
))
fig_vol.update_layout(title='Volume', height=200, template='plotly_white')
st.plotly_chart(fig_vol, use_container_width=True)

st.markdown("---")

# prediction 
st.subheader("Next Day Price Prediction")

if st.button("Predict Now", type="primary"):
    with st.spinner("Running LSTM model..."):
        predicted_price, scaler = predict_next_day(symbol, df_feat)

    if predicted_price is not None:
        price_diff = predicted_price - current_price
        price_diff_pct = (price_diff / current_price) * 100

        #  buy/sell signal 
        news_items, news_score, news_sentiment = get_news_sentiment(symbol)
        rsi_label, rsi_bullish = get_rsi_signal(df_feat)
        ma_bullish = df_feat['Close'].iloc[-1] > df_feat['EMA_20'].iloc[-1]
        price_bullish = predicted_price > current_price

        bullish_signals = sum([
            price_bullish,
            ma_bullish,
            rsi_bullish is True,
            news_score > 0
        ])

        if bullish_signals >= 3:
            signal = " BUY"
            signal_color = "green"
            signal_reason = "Majority of signals (price prediction, MA, RSI, sentiment) are positive"
        elif bullish_signals <= 1:
            signal = " SELL"
            signal_color = "red"
            signal_reason = "Majority of signals are negative"
        else:
            signal = "HOLD"
            signal_color = "orange"
            signal_reason = "Mixed signals — wait for clearer direction"

        # display prediction
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Price (Next Day)",
                  f"NPR {predicted_price:,.2f}",
                  f"{price_diff:+.2f} ({price_diff_pct:+.2f}%)")
        c2.metric("Current Price", f"NPR {current_price:,.2f}")
        c3.metric("Signal", signal)

        st.markdown(f"""
        <div style='padding:16px; border-radius:8px; border-left: 5px solid {signal_color};
                    background:#f9f9f9; margin:10px 0'>
            <b>Signal Reasoning:</b> {signal_reason}<br><br>
            • Price prediction: {"Above current" if price_bullish else " Below current"}<br>
            • Price vs EMA20: {"Above (bullish)" if ma_bullish else "Below (bearish)"}<br>
            • RSI: {rsi_label}<br>
            • News sentiment: {news_sentiment} (score: {news_score:+.2f})
        </div>
        """, unsafe_allow_html=True)

        # news 
        st.markdown("---")
        st.subheader(f"Latest News — {symbol}")

        if news_items:
            for item in news_items:
                st.markdown(f"**{item['sentiment']}** — {item['headline']}")
        else:
            st.info("No recent news found for this symbol.")

        # RSI chart 
        st.markdown("---")
        st.subheader("RSI (14)")
        rsi_data = df_feat[['RSI']].tail(chart_days).copy()
        rsi_data.index = df_chart['Date'].values[-len(rsi_data):]

        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(
            x=rsi_data.index, y=rsi_data['RSI'],
            name='RSI', line=dict(color='purple')
        ))
        fig_rsi.add_hline(y=70, line_dash='dash', line_color='red',
                          annotation_text='Overbought (70)')
        fig_rsi.add_hline(y=30, line_dash='dash', line_color='green',
                          annotation_text='Oversold (30)')
        fig_rsi.update_layout(height=250, template='plotly_white')
        st.plotly_chart(fig_rsi, use_container_width=True)

else:
    st.info("Click **Predict Now** to run the LSTM model and get a buy/sell signal.")


st.markdown("---")
st.caption("Data: ShareSansar Nepal | Model: LSTM trained on NEPSE historical data")