import streamlit as st
import pickle
import numpy as np
import joblib
import pandas as pd
import logging

logging.basicConfig(
    filename="logs/streamlit.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


st.title("Bank Credit Prediction")

# load model
with open("models/best_model.pkl", "rb") as f:
    model = pickle.load(f)

scaler = joblib.load("models/scaler.pkl")
feature_names = joblib.load("models/feature_names.pkl")

st.write("Enter the client data below:")

# ----------------------------------------------------
# Replace these with the actual columns from your train file.
# Use the SAME ORDER used during model training.
# ----------------------------------------------------

# Examples (replace them according to your dataset):
age = st.number_input("Age", 18, 100, 30)
annual_income = st.number_input("Annual Income", 0.0, 500000.0, 20000.0)
monthly_salary = st.number_input("Monthly Inhand Salary", 0.0, 50000.0, 3000.0)
interest_rate = st.number_input("Interest Rate (%)", 0.0, 50.0, 5.0)
credit_mix = st.selectbox("Credit Mix (0 = Bad, 1 = Standard, 2 = Good)", [0, 1, 2])
outstanding_debt = st.number_input("Outstanding Debt", 0.0, 500000.0, 10000.0)
credit_ratio = st.number_input("Credit Utilization Ratio", 0.0, 1.0, 0.3)
payment_min = st.selectbox("Payment of Minimum Amount (0 = No, 1 = Yes)", [0, 1])
total_emi = st.number_input("Total EMI per Month", 0.0, 50000.0, 500.0)
monthly_balance = st.number_input("Monthly Balance", -50000.0, 50000.0, 1000.0)
num_credit_card = st.number_input("Number of Credit Cards", 0, 20, 2)
delay_days = st.number_input("Delay from Due Date (days)", 0, 60, 0)

# add as many inputs as your REAL dataset requires
# make sure order matches training order

# prepare input
features = np.array([[age,
    annual_income,
    monthly_salary,
    interest_rate,
    credit_mix,
    outstanding_debt,
    credit_ratio,
    payment_min,
    total_emi,
    monthly_balance,
    num_credit_card,
    delay_days]])

input_df = pd.DataFrame([features[0]], columns=feature_names)
features_scaled = scaler.transform(input_df)


# predict
if st.button("Predict"):
    pred = model.predict(features_scaled)[0]

    logging.info(f"Prediction: {features.tolist()} => result = {pred}")

    if pred == 2:
        st.success("✅ Credit Score: GOOD")
    elif pred == 1:
        st.warning("⚠️ Credit Score: STANDARD")
    else:
        st.error("❌ Credit Score: POOR")
