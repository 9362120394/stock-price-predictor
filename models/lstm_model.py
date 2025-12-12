import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
import streamlit as st

# ----------------------------------------------------------------------
# Console version (original)
# ----------------------------------------------------------------------
def run_lstm_model():
    print("Running LSTM Model...")

    ticker = "AAPL"
    data = yf.download(ticker, start="2010-01-01")

    close_prices = data["Close"].values.reshape(-1, 1)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close_prices)

    def create_dataset(series, window=60):
        X, y = [], []
        for i in range(window, len(series)):
            X.append(series[i-window:i])
            y.append(series[i])
        return np.array(X), np.array(y)

    X, y = create_dataset(scaled)

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
        LSTM(50),
        Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse")
    model.fit(X_train, y_train, epochs=10, batch_size=32)

    predictions = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions)
    actual = scaler.inverse_transform(y_test)

    plt.figure(figsize=(10, 5))
    plt.plot(actual, label="Actual Price")
    plt.plot(predictions, label="Predicted Price")
    plt.title("LSTM Stock Price Prediction")
    plt.xlabel("Days")
    plt.ylabel("Price")
    plt.legend()
    plt.show()

# ----------------------------------------------------------------------
# Streamlit version (needed for app.py)
# ----------------------------------------------------------------------
def run_lstm_model_streamlit(ticker="AAPL", start="2010-01-01"):
    st.write(f"### LSTM Prediction for {ticker}")

    data = yf.download(ticker, start=start)

    if data.empty:
        st.error("Invalid ticker or no data available!")
        return

    close_prices = data["Close"].values.reshape(-1, 1)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close_prices)

    def create_dataset(series, window=60):
        X, y = [], []
        for i in range(window, len(series)):
            X.append(series[i-window:i])
            y.append(series[i])
        return np.array(X), np.array(y)

    X, y = create_dataset(scaled)

    if len(X) < 100:
        st.error("Not enough data. Try selecting an earlier start date.")
        return

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(60, 1)),
        LSTM(50),
        Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse")

    st.info("Training LSTM model... (about 10 seconds)")
    model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0)

    predictions = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions)
    actual = scaler.inverse_transform(y_test)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(actual, label="Actual")
    ax.plot(predictions, label="Predicted")
    ax.set_title("LSTM Stock Price Prediction")
    ax.legend()

    st.pyplot(fig)
