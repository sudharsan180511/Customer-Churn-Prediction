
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

# Custom Dark Theme CSS
st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

p, label {
    color: #CBD5E1 !important;
}

div[data-testid="stMetric"] {
    background-color: #172338;
    border: 1px solid #263750;
    padding: 22px;
    border-radius: 14px;
}

div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] div {
    background-color: #172338;
    color: #F8FAFC;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #1D4ED8;
    color: white;
    border: none;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #263750;
    border-radius: 10px;
}

hr {
    border-color: #263750;
}

</style>
""", unsafe_allow_html=True)


# Header
st.markdown("""
<div style="
    background: linear-gradient(120deg, #172554, #172338);
    padding: 30px;
    border-radius: 16px;
    border: 1px solid #263750;
    margin-bottom: 25px;
">
    <h1 style="margin:0; color:#FFFFFF;">
        📊 Customer Churn Prediction
    </h1>
    <p style="color:#CBD5E1; margin-top:10px;">
        AI-powered customer analytics and churn risk assessment
    </p>
</div>
""", unsafe_allow_html=True)


# Customer Input Section
st.subheader("👤 Customer Information")
st.write("Enter the customer details below to predict churn probability.")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Personal Details")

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

        total_spend = st.number_input(
            "Total Spend",
            min_value=0.0,
            value=500.0
        )

    with col2:
        st.markdown("### Subscription Details")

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

        last_interaction = st.number_input(
            "Last Interaction",
            min_value=0,
            value=10
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "🔮 Predict Customer Churn"
    )


# Prediction
if submitted:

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

    prediction = model.predict(customer_data)[0]

    probability = model.predict_proba(customer_data)[0][1]

    # Risk level
    if probability < 0.30:
        risk = "Low Risk"
        risk_color = "#22C55E"

    elif probability < 0.60:
        risk = "Medium Risk"
        risk_color = "#F59E0B"

    else:
        risk = "High Risk"
        risk_color = "#EF4444"

    st.markdown("---")
    st.subheader("📈 Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        if prediction == 1:
            st.error("⚠️ Customer is likely to CHURN")
        else:
            st.success("✅ Customer is likely to STAY")

    with result_col2:
        st.markdown(
            f"""
            <div style="
                background-color:#172338;
                padding:15px;
                border-radius:12px;
                border-left:5px solid {risk_color};
            ">
                <p style="margin:0;">Risk Assessment</p>
                <h2 style="color:{risk_color}; margin:5px 0;">
                    {risk}
                </h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### Churn Probability")

    st.metric(
        label="Probability",
        value=f"{probability:.2%}"
    )

    st.progress(float(probability))

    st.caption(
        "This percentage represents the model's estimated probability of churn."
    )

    st.markdown("---")
    st.subheader("📋 Customer Details")

    st.dataframe(
        customer_data,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Prediction generated using the trained Machine Learning model."
    )
