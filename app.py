# app.py
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import requests
from textblob import TextBlob
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
import joblib

st.set_page_config(page_title="Stock Direction Predictor", layout="wide")

st.title("📈 Stock Direction Prediction (LSTM + Sentiment)")
st.markdown("Predict if a stock's price will go UP or DOWN tomorrow. Includes confidence % and news sentiment.")

# Load model & scaler
try:
    model = load_model('stock_direction_model.h5')
    scaler = joblib.load('scaler.save')
    st.success("✅ Model and scaler loaded.")
except Exception as e:
    st.error(f"Model or scaler not found: {e}")
    st.stop()

def compute_indicators(df):
    df['MA_10'] = df['Close'].rolling(window=10).mean()
    df['MA_50'] = df['Close'].rolling(window=50).mean()
    delta = df['Close'].diff(1)
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))
    df = df.dropna()
    return df

def fetch_and_predict(ticker, start_date, end_date):
    data = yf.download(ticker, start=start_date, end=end_date)
    if data.empty:
        return None, "No data"
    data = compute_indicators(data)
    features = data[['Close','MA_10','MA_50','RSI']].values
    # Use the saved scaler (assumes scaler was fit on same features)
    scaled = scaler.transform(features)
    if len(scaled) < 60:
        return None, "Not enough data (need at least 60 days)"
    X_future = scaled[-60:]
    X_future = np.reshape(X_future, (1, X_future.shape[0], X_future.shape[1]))
    pred_prob = model.predict(X_future)[0][0]
    prediction = int(pred_prob > 0.5)
    confidence = round(pred_prob*100 if prediction==1 else (1-pred_prob)*100, 2)
    return {
        "data": data,
        "pred_prob": float(pred_prob),
        "prediction": prediction,
        "confidence": confidence
    }, None

def fetch_news_sentiment(ticker):
    try:
        # Yahoo Finance RSS feed
        news_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
        r = requests.get(news_url, timeout=10)
        df = pd.read_xml(r.text)
        df['sentiment'] = df['title'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)
        avg_sentiment = df['sentiment'].mean()
        return avg_sentiment, df[['title','link']].head(5)
    except Exception as e:
        return 0.0, None

# Sidebar inputs
st.sidebar.header("Inputs")
ticker = st.sidebar.text_input("Ticker (e.g., AAPL)", value="AAPL")
start_date = st.sidebar.date_input("Start date", pd.to_datetime("2015-01-01"))
end_date = st.sidebar.date_input("End date", pd.to_datetime("today"))

if st.sidebar.button("Fetch & Predict"):
    result, err = fetch_and_predict(ticker, start_date, end_date)
    if err:
        st.error(err)
    else:
        data = result['data']
        pred_prob = result['pred_prob']
        prediction = result['prediction']
        confidence = result['confidence']

        st.subheader("🔮 Model Prediction")
        label = "UP ✅" if prediction == 1 else "DOWN ❌"
        st.markdown(f"**Model:** {label}   \n**Confidence:** {confidence}%   \n**Raw probability (sigmoid):** {pred_prob:.4f}")

        # fetch news sentiment
        avg_sentiment, news_df = fetch_news_sentiment(ticker)
        sentiment_label = "Positive" if avg_sentiment > 0.05 else "Negative" if avg_sentiment < -0.05 else "Neutral"
        st.subheader("📰 News Sentiment")
        st.markdown(f"**Average Sentiment:** {sentiment_label} ({avg_sentiment:.2f})")
        if news_df is not None:
            st.write("Recent headlines:")
            for i, row in news_df.iterrows():
                st.markdown(f"- [{row['title']}]({row['link']})")

        # combine verdict simple heuristic
        if avg_sentiment > 0.1 and prediction == 1:
            final_verdict = "📈 UP (Model + Positive News)"
        elif avg_sentiment < -0.1 and prediction == 0:
            final_verdict = "📉 DOWN (Model + Negative News)"
        elif avg_sentiment > 0.1 and prediction == 0:
            final_verdict = "⚠️ Mixed: Model says DOWN, News Positive"
        elif avg_sentiment < -0.1 and prediction == 1:
            final_verdict = "⚠️ Mixed: Model says UP, News Negative"
        else:
            final_verdict = "🤔 Neutral/Mixed Signals"

        st.subheader("✅ Combined Verdict")
        st.markdown(f"**{final_verdict}**")

        # plot closing price
        st.subheader(f"📈 {ticker} Closing Price")
        fig, ax = plt.subplots(figsize=(10,4))
        ax.plot(data.index, data['Close'], label='Close')
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.legend()
        st.pyplot(fig)

        st.subheader("📋 Latest Indicators")
        st.write(data[['Close','MA_10','MA_50','RSI']].tail(1))