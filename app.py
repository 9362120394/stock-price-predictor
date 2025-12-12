import streamlit as st
from models.linear_model import run_linear_model_streamlit
from models.lstm_model import run_lstm_model_streamlit

st.title("📈 Stock Price Predictor")
st.subheader("Predict future stock prices using ML models")

ticker = st.text_input("Enter Stock Ticker (e.g. AAPL, TSLA, MSFT)", "AAPL")
start = st.date_input("Start Date", value=None)
model_choice = st.selectbox("Select Model", ["Linear Regression", "LSTM Neural Network"])

if st.button("Predict"):
    if start is None:
        st.error("Please select a valid start date.")
    else:
        if model_choice == "Linear Regression":
            run_linear_model_streamlit(ticker, str(start))
        else:
            run_lstm_model_streamlit(ticker, str(start))
