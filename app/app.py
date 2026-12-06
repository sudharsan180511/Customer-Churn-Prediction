import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
model = joblib.load(BASE_DIR / "models" / "churn_model.pkl")


# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# Title
st.title("📊 Customer Churn Prediction")
st.write("Predict whether a customer is likely to churn.")


# Customer inputs

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=30
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

tenure = st.number_input(
    "Tenure",
    min_value=0,
    value=10
)

usage_frequency = st.number_input(
    "Usage Frequency",
    min_value=0,
    value=20
)

support_calls = st.number_input(
    "Support Calls",
    min_value=0,
    value=3
)

payment_delay = st.number_input(
    "Payment Delay",
    min_value=0,
    value=5
)

subscription_type = st.selectbox(
    "Subscription Type",
    ["Basic", "Standard", "Premium"]
)

contract_length = st.selectbox(
    "Contract Length",
    ["Monthly", "Quarterly", "Annual"]
)

total_spend = st.number_input(
    "Total Spend",
    min_value=0.0,
    value=500.0
)

last_interaction = st.number_input(
    "Last Interaction",
    min_value=0,
    value=10
)


# Prediction button

if st.button("🔮 Predict Churn"):

    customer_data = pd.DataFrame({
        "Age": [age],
        "Gender": [gender],
        "Tenure": [tenure],
        "Usage Frequency": [usage_frequency],
        "Support Calls": [support_calls],
        "Payment Delay": [payment_delay],
        "Subscription Type": [subscription_type],
        "Contract Length": [contract_length],
        "Total Spend": [total_spend],
        "Last Interaction": [last_interaction]
    })

    # Prediction
    prediction = model.predict(customer_data)[0]

    # Churn probability
    probability = model.predict_proba(customer_data)[0][1]

    # Risk level
    if probability < 0.30:
        risk = "Low Risk"
    elif probability < 0.60:
        risk = "Medium Risk"
    else:
        risk = "High Risk"

    # Display prediction
    if prediction == 1:
        st.error("⚠️ Customer is likely to CHURN")
    else:
        st.success("✅ Customer is likely to STAY")

    # Display probability
    st.metric(
        "Churn Probability",
        f"{probability:.2%}"
    )

    # Display risk
    st.write(f"### Risk Level: {risk}")

    # Display customer data
    st.subheader("Customer Details")
    st.dataframe(customer_data)