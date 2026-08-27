
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Page configuration
st.set_page_config(
    page_title="Bitcoin Price Predictor",
    page_icon="₿",
    layout="centered"
)

# Load model and scaler
model = load_model("bitcoin_lstm_model.keras")
scaler = joblib.load("bitcoin_scaler.pkl")

# Title
st.title("₿ Bitcoin Price Prediction")
st.write("### LSTM-based Next-Day Bitcoin Price Predictor")

st.info(
    "The model uses the previous 60 days of Bitcoin closing prices "
    "to predict the next day's closing price."
)

# Upload CSV
uploaded_file = st.file_uploader(
    "Upload Bitcoin historical data (CSV)",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # Check Close column
    if "Close" not in df.columns:
        st.error("The uploaded CSV must contain a 'Close' column.")
    else:

        # Remove missing Close values
        close_prices = df["Close"].dropna().values.reshape(-1, 1)

        if len(close_prices) < 60:
            st.error("Please upload a dataset containing at least 60 closing prices.")

        else:

            # Take the most recent 60 prices
            last_60 = close_prices[-60:]

            # Scale using trained scaler
            scaled_data = scaler.transform(last_60)

            # Reshape for LSTM
            X_input = scaled_data.reshape(1, 60, 1)

            # Predict
            prediction_scaled = model.predict(X_input, verbose=0)

            # Convert prediction back to original price
            prediction = scaler.inverse_transform(
                prediction_scaled
            )[0][0]

            st.success("Prediction generated successfully!")

            st.metric(
                label="Predicted Next-Day Bitcoin Price",
                value=f"${prediction:,.2f}"
            )

            st.subheader("Recent Bitcoin Closing Prices")

            chart_data = pd.DataFrame({
                "Close Price": close_prices[-60:].flatten()
            })

            st.line_chart(chart_data)
