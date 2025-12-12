import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import streamlit as st

def run_linear_model_streamlit(ticker="AAPL", start="2015-01-01"):
    st.write(f"### Linear Regression Prediction for {ticker}")

    data = yf.download(ticker, start=start)
    data["Target"] = data["Close"].shift(-1)
    data = data.dropna()

    X = data[["Close"]]
    y = data["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)

    st.write(f"**Mean Squared Error:** {mse}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(y_test.values, label="Actual")
    ax.plot(predictions, label="Predicted")
    ax.legend()
    ax.set_title("Linear Regression Stock Price Prediction")

    st.pyplot(fig)
