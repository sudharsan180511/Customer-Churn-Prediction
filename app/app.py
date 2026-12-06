
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# --------------------------------------------------
# CUSTOM DARK THEME
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: #0B1120;
    color: #F1F5F9;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: #F8FAFC !important;
}

p, label, span {
    color: #CBD5E1;
}

/* Header */
.hero {
    background: linear-gradient(120deg, #172554, #1E293B);
    padding: 35px;
    border-radius: 18px;
    border: 1px solid #334155;
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 36px;
    margin-bottom: 10px;
    color: white !important;
}

.hero p {
    font-size: 16px;
    margin-bottom: 0;
}

/* Input sections */
.section-card {
    background: #111C2F;
    border: 1px solid #293B55;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 15px;
}

/* Input fields */
div[data-testid="stNumberInput"] input {
    background-color: #172338;
    color: white;
}

div[data-testid="stSelectbox"] > div > div {
    background-color: #172338;
    color: white;
}

/* Buttons */
.stFormSubmitButton button {
    background: linear-gradient(90deg, #2563EB, #4F46E5);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 48px;
    font-weight: 700;
    font-size: 16px;
    width: 100%;
}

.stFormSubmitButton button:hover {
    background: #1D4ED8;
    color: white;
}

/* Result cards */
.result-card {
    padding: 25px;
    border-radius: 15px;
    min-height: 135px;
    border: 1px solid;
}

.probability-card {
    background: #172338;
    border: 1px solid #293B55;
    padding: 25px;
    border-radius: 15px;
    margin-top: 15px;
}

/* Dataframe */
div[data-testid="stDataFrame"] {
    border: 1px solid #293B55;
    border-radius: 12px;
}

/* Divider */
hr {
    border-color: #293B55;
}

.footer {
    text-align: center;
    color: #64748B;
    font-size: 13px;
    padding-top: 25px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>📊 Customer Churn Prediction</h1>
    <p>AI-powered customer analytics and intelligent churn risk assessment</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# CUSTOMER INFORMATION
# --------------------------------------------------

st.subheader("👤 Customer Information")

st.write(
    "Enter the customer details below to analyze "
    "the probability of customer churn."
)

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 👤 Personal Details")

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
        st.markdown("### 💳 Subscription Details")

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
        "🔮 Predict Customer Churn",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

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

    try:
        prediction = model.predict(customer_data)[0]
        probability = model.predict_proba(customer_data)[0][1]

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    probability_percent = probability * 100

    # Risk assessment
    if probability < 0.30:
        risk = "Low Risk"
        risk_color = "#22C55E"
        risk_bg = "#10291F"

    elif probability < 0.60:
        risk = "Medium Risk"
        risk_color = "#F59E0B"
        risk_bg = "#302510"

    else:
        risk = "High Risk"
        risk_color = "#EF4444"
        risk_bg = "#301719"

    # Prediction result
    if prediction == 1:
        result_text = "Customer is likely to CHURN"
        result_icon = "⚠️"
        result_color = "#EF4444"
        result_bg = "#301719"
    else:
        result_text = "Customer is likely to STAY"
        result_icon = "✅"
        result_color = "#22C55E"
        result_bg = "#10291F"

    # --------------------------------------------------
    # RESULTS DASHBOARD
    # --------------------------------------------------

    st.markdown("---")
    st.subheader("📈 Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.markdown(
            f"""
            <div class="result-card"
                 style="background:{result_bg};
                        border-color:{result_color};
                        border-left:6px solid {result_color};">
                <h3 style="color:{result_color};">
                    {result_icon} {result_text}
                </h3>
                <p>Machine Learning Prediction</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with result_col2:
        st.markdown(
            f"""
            <div class="result-card"
                 style="background:{risk_bg};
                        border-color:{risk_color};
                        border-left:6px solid {risk_color};">
                <p>Risk Assessment</p>
                <h1 style="color:{risk_color};">{risk}</h1>
            </div>
            """,
            unsafe_allow_html=True
        )

    # --------------------------------------------------
    # CHURN PROBABILITY
    # --------------------------------------------------

    st.markdown("### 📊 Churn Probability")

    st.markdown(
        f"""
        <div class="probability-card">
            <p>Estimated Churn Probability</p>
            <h1 style="font-size:42px;">
                {probability_percent:.2f}%
            </h1>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.progress(float(probability))

    st.caption(
        "This percentage represents the model's estimated "
        "probability of customer churn."
    )

    # --------------------------------------------------
    # CUSTOMER DETAILS
    # --------------------------------------------------

    st.markdown("---")
    st.subheader("📋 Customer Details")

    st.dataframe(
        customer_data,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Prediction generated using the trained "
        "Machine Learning model."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown("""
<div class="footer">
    Customer Churn Prediction System |
    Powered by Machine Learning
</div>
""", unsafe_allow_html=True)
