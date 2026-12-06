
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# 1. LOAD MODEL AND DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

model = joblib.load(BASE_DIR / "models" / "churn_model.pkl")

DATA_PATH = BASE_DIR / "data" / "customer_churn_dataset-testing-master.csv"

# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# 3. SESSION STATE
# ==========================================

if "show_analytics" not in st.session_state:
    st.session_state.show_analytics = False

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

# ==========================================
# 4. CUSTOM DARK THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

h1, h2, h3, h4 {
    color: #F8FAFC !important;
}

p, label {
    color: #CBD5E1 !important;
}

div[data-testid="stMetric"] {
    background-color: #172338;
    border: 1px solid #263750;
    padding: 20px;
    border-radius: 14px;
}

div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] div {
    background-color: #172338;
    color: #F8FAFC;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #2563EB, #4F46E5);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 13px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #1D4ED8;
    color: white;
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

# ==========================================
# 5. HEADER
# ==========================================

st.markdown("""
<div style="
    background:linear-gradient(120deg,#172554,#172338);
    padding:35px;
    border-radius:18px;
    border:1px solid #263750;
    margin-bottom:30px;
">
    <h1 style="color:white;margin:0;">
        📊 Customer Churn Prediction
    </h1>
    <p style="color:#CBD5E1;margin-top:12px;">
        AI-powered customer analytics and churn risk assessment
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 6. CUSTOMER INFORMATION
# ==========================================

st.subheader("👤 Customer Information")

st.write(
    "Enter the customer details below to predict churn probability."
)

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

# ==========================================
# 7. CUSTOMER PREDICTION
# ==========================================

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

    probabilities = model.predict_proba(customer_data)[0]

    # Find probability belonging to class 1 (Churn)
    class_index = list(model.classes_).index(1)

    probability = probabilities[class_index]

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

    # Save result in session state

    st.session_state.prediction_result = {
        "customer_data": customer_data,
        "prediction": prediction,
        "probability": probability,
        "risk": risk,
        "risk_color": risk_color,
        "risk_bg": risk_bg,
        "result_text": result_text,
        "result_icon": result_icon,
        "result_color": result_color,
        "result_bg": result_bg
    }

# ==========================================
# 8. DISPLAY PREDICTION RESULTS
# ==========================================

result = st.session_state.prediction_result

if result is not None:

    st.markdown("---")

    st.subheader("📈 Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        st.markdown(
            f"""
            <div style="
                background:{result['result_bg']};
                border:1px solid {result['result_color']};
                border-left:5px solid {result['result_color']};
                padding:25px;
                border-radius:14px;
                min-height:110px;
                display:flex;
                align-items:center;
            ">
                <h4 style="color:{result['result_color']};">
                    {result['result_icon']}
                    {result['result_text']}
                </h4>
            </div>
            """,
            unsafe_allow_html=True
        )

    with result_col2:

        st.markdown(
            f"""
            <div style="
                background:{result['risk_bg']};
                border:1px solid {result['risk_color']};
                border-left:5px solid {result['risk_color']};
                padding:20px;
                border-radius:14px;
                min-height:110px;
            ">
                <p>Risk Assessment</p>
                <h2 style="color:{result['risk_color']};">
                    {result['risk']}
                </h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### Churn Probability")

    st.metric(
        "Estimated Probability",
        f"{result['probability']:.2%}"
    )

    st.progress(float(result["probability"]))

    st.caption(
        "This percentage represents the model's estimated probability of customer churn."
    )

    st.markdown("---")

    st.subheader("📋 Customer Details")

    st.dataframe(
        result["customer_data"],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Prediction generated using the trained Machine Learning model."
    )

# ==========================================
# 9. ANALYTICS DASHBOARD BUTTON
# ==========================================

st.markdown("---")

st.subheader("📊 Customer Analytics")

if st.session_state.show_analytics:

    button_label = "✖ Hide Analytics Dashboard"

else:

    button_label = "📈 View Analytics Dashboard"

if st.button(button_label, use_container_width=True):

    st.session_state.show_analytics = not st.session_state.show_analytics

    st.rerun()

# ==========================================
# 10. ANALYTICS DASHBOARD
# ==========================================

if st.session_state.show_analytics:

    st.markdown("---")

    st.markdown("""
    <div style="
        background:linear-gradient(120deg,#172554,#172338);
        padding:25px;
        border-radius:15px;
        border:1px solid #263750;
        margin-bottom:25px;
    ">
        <h2 style="color:white;">📊 Customer Analytics Dashboard</h2>
        <p style="color:#CBD5E1;">
            Explore customer behaviour and churn patterns.
        </p>
    </div>
    """, unsafe_allow_html=True)

    try:

        df = pd.read_csv(DATA_PATH)

        # Convert churn values into readable labels

        if pd.api.types.is_numeric_dtype(df["Churn"]):

            df["Churn Status"] = df["Churn"].map({
                0: "Stay",
                1: "Churn"
            }).fillna(df["Churn"].astype(str))

        else:

            df["Churn Status"] = df["Churn"].astype(str)

        # --------------------------------------
        # KPI METRICS
        # --------------------------------------

        total_customers = len(df)

        churn_count = (df["Churn Status"] == "Churn").sum()

        stay_count = (df["Churn Status"] == "Stay").sum()

        churn_rate = (
            churn_count / total_customers * 100
            if total_customers > 0 else 0
        )

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

        metric2.metric(
            "Churned Customers",
            f"{churn_count:,}"
        )

        metric3.metric(
            "Customers Stayed",
            f"{stay_count:,}"
        )

        metric4.metric(
            "Churn Rate",
            f"{churn_rate:.2f}%"
        )

        st.markdown("---")

        # --------------------------------------
        # GRAPH 1: CHURN VS STAY
        # --------------------------------------

        st.subheader("1. Churn vs Stay Distribution")

        churn_distribution = (
            df["Churn Status"]
            .value_counts()
            .reindex(["Churn", "Stay"], fill_value=0)
        )

        st.bar_chart(
            churn_distribution,
            color="#3B82F6",
            height=350
        )

        st.caption(
            "Distribution of customers who churned and stayed."
        )

        st.markdown("---")

        # --------------------------------------
        # GRAPH 2: SUBSCRIPTION TYPE
        # --------------------------------------

        st.subheader("2. Subscription Type Distribution")

        subscription_distribution = (
            df["Subscription Type"].value_counts()
        )

        st.bar_chart(
            subscription_distribution,
            color="#8B5CF6",
            height=350
        )

        st.caption(
            "Number of customers in each subscription category."
        )

        st.markdown("---")

        # --------------------------------------
        # GRAPH 3: CONTRACT LENGTH
        # --------------------------------------

        st.subheader("3. Contract Length Distribution")

        contract_distribution = (
            df["Contract Length"].value_counts()
        )

        st.bar_chart(
            contract_distribution,
            color="#06B6D4",
            height=350
        )

        st.caption(
            "Customer distribution based on contract duration."
        )

        st.markdown("---")

        # --------------------------------------
        # GRAPH 4: SUPPORT CALLS BY CHURN
        # --------------------------------------

        st.subheader("4. Average Support Calls by Customer Status")

        support_analysis = (
            df.groupby("Churn Status")["Support Calls"]
            .mean()
        )

        st.bar_chart(
            support_analysis,
            color="#F59E0B",
            height=350
        )

        st.caption(
            "Average support calls for churned and retained customers."
        )

        st.markdown("---")

        # --------------------------------------
        # GRAPH 5: PAYMENT DELAY BY CHURN
        # --------------------------------------

        st.subheader("5. Average Payment Delay by Customer Status")

        payment_analysis = (
            df.groupby("Churn Status")["Payment Delay"]
            .mean()
        )

        st.bar_chart(
            payment_analysis,
            color="#EF4444",
            height=350
        )

        st.caption(
            "Average payment delay for churned and retained customers."
        )

        st.markdown("---")

        st.success(
            "Analytics dashboard loaded successfully!"
        )

    except Exception as e:

        st.error(
            f"Unable to load analytics dashboard: {e}"
        )

# ==========================================
# 11. FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;padding:15px;">
    <p style="color:#64748B;">
        Customer Churn Prediction System
    </p>
    <p style="color:#64748B;font-size:13px;">
        Powered by Machine Learning
    </p>
</div>
""", unsafe_allow_html=True)
