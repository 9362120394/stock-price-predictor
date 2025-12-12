import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
import streamlit as st

# -------------------------------------------------------------------
# Streamlit-compatible LSTM model function
# -------------------------------------------------------------------
def run_lstm_model_streamlit(ticker="AAPL", start="2010-01-01"):
    st.write(f"### LSTM Prediction for {ticker}")

    # Load data
    data = yf.download(ticker, start=start)
    
    if data.empty:
        st.error("Invalid ticker or no data found.")
        return

    close_prices = data["Close"].values.reshape(-1, 1)

    # Normalize prices
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(close_prices)

    # Create dataset windowed sequences
    def create_dataset(series, window=60):
        X, y = [], []
        for i in range(window, len(series)):
            X.append(series[i-window:i])
            y.append(series[i])
        return np.array(X), np.array(y)

    X, y = create_dataset(scaled)

    if len(X) < 100:
        st.error("Not enough data for LSTM model. Choose an earlier start date.")
        return

    # Train-test split
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Build LSTM model
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(60, 1)),
        LSTM(50),
        Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse")

    st.write("Training LSTM model... (this may take 10–20 seconds)")
    model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0)

    # Make predictions
    predictions = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions)
    actual = scaler.inverse_transform(y_test)

    # Plot results
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(actual, label="Actual Price")
    ax.plot(predictions, label="Predicted Price")
    ax.set_title("LSTM Stock Price Prediction")
    ax.set_xlabel("Days")
    ax.set_ylabel("Price")
    ax.legend()

    st.pyplot(fig)
