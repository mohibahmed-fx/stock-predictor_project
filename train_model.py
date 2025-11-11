# train_model.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
import yfinance as yf

def compute_technical_indicators(df):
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

def load_data(ticker='AAPL', start='2015-01-01', end=None):
    if end is None:
        end = pd.to_datetime("today").strftime("%Y-%m-%d")
    df = yf.download(ticker, start=start, end=end)
    return df

def prepare_dataset(df, seq_len=60):
    df = compute_technical_indicators(df)
    features = df[['Close','MA_10','MA_50','RSI']].values
    scaler = MinMaxScaler(feature_range=(0,1))
    scaled = scaler.fit_transform(features)
    # target: 1 if next day's close > today's close else 0
    df = df.reset_index(drop=True)
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df = df.dropna()  # drop last row because of shift
    labels = df['Target'].values

    X, y = [], []
    for i in range(seq_len, len(scaled)):
        X.append(scaled[i-seq_len:i])
        y.append(labels[i])
    X = np.array(X)
    y = np.array(y)
    return X, y, scaler

def build_model(input_shape):
    model = Sequential()
    model.add(LSTM(64, return_sequences=True, input_shape=input_shape))
    model.add(LSTM(64))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))  # binary
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    # ========= Config =========
    ticker = "AAPL"           # change as needed
    start_date = "2015-01-01"
    seq_len = 60
    epochs = 25
    batch_size = 32
    # ==========================

    print("Loading data...")
    df = load_data(ticker=ticker, start=start_date)
    if df.empty:
        raise SystemExit("No data downloaded. Check ticker or network.")

    print("Preparing dataset...")
    X, y, scaler = prepare_dataset(df, seq_len=seq_len)
    print(f"Total samples: {len(X)}")

    # Train/test split (time-series split)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = build_model((X_train.shape[1], X_train.shape[2]))
    print(model.summary())

    early = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    print("Training...")
    model.fit(X_train, y_train, validation_data=(X_test, y_test),
              epochs=epochs, batch_size=batch_size, callbacks=[early])

    print("Evaluating...")
    preds = (model.predict(X_test) > 0.5).astype(int)
    print("Accuracy:", accuracy_score(y_test, preds))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    print("Classification report:\n", classification_report(y_test, preds))

    # Save model
    model.save("stock_direction_model.h5")
    print("Saved model to stock_direction_model.h5")
    # Save scaler for inference if you want (optional)
    import joblib
    joblib.dump(scaler, "scaler.save")
    print("Saved scaler to scaler.save")