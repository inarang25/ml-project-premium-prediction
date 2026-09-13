import streamlit as st
import pandas as pd
from prediction_helper import predict

st.set_page_config(
    page_title="Premium Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .main { padding-top: 1rem; }
    .hero {
        background: linear-gradient(135deg, #0F4C81 0%, #1B6CA8 100%);
        padding: 2rem 2.2rem; border-radius: 16px; color: white; margin-bottom: 1.5rem;
    }
    .hero h1 { margin: 0; font-size: 1.9rem; }
    .hero p { margin: 0.4rem 0 0 0; opacity: 0.9; font-size: 0.95rem; }
    .result-card {
        background: #F7F9FC; border: 1px solid #E3E8EF; border-radius: 16px;
        padding: 1.6rem; text-align: center;
    }
    .result-card .amount { font-size: 2.6rem; font-weight: 700; color: #0F4C81; }
    .result-card .label { color: #5B6B7C; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .factor-row { display: flex; justify-content: space-between; padding: 0.35rem 0; border-bottom: 1px solid #EEF1F5; font-size: 0.9rem; }
    section[data-testid="stSidebar"] { background-color: #F7F9FC; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🩺 Health Insurance Premium Predictor</h1>
    <p>Estimate an annual premium from lifestyle, health, and policy details — powered by segmented ML models (age ≤25 vs 26+).</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar inputs, grouped into logical sections
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Your Details")

    with st.expander("👤 Personal", expanded=True):
        age = st.slider("Age", 18, 100, 30)
        gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
        marital_status = st.radio("Marital Status", ["Unmarried", "Married"], horizontal=True)
        number_of_dependants = st.slider("Number of Dependants", 0, 10, 0)
        region = st.selectbox("Region", ["Northeast", "Northwest", "Southeast", "Southwest"])

    with st.expander("💰 Financial", expanded=True):
        income_lakhs = st.slider("Annual Income (₹ Lakhs)", 1, 100, 10)
        employment_status = st.selectbox("Employment Status", ["Salaried", "Self-Employed", "Freelancer"])
        insurance_plan = st.select_slider("Insurance Plan", ["Bronze", "Silver", "Gold"])

    with st.expander("🏃 Health & Lifestyle", expanded=True):
        bmi_category = st.selectbox("BMI Category", ["Normal", "Overweight", "Obesity", "Underweight"])
        smoking_status = st.selectbox("Smoking Status", ["No Smoking", "Occasional", "Regular"])
        genetical_risk = st.slider("Genetical Risk (0 = none, 5 = high)", 0, 5, 0)
        medical_history = st.selectbox("Medical History", [
            "No Disease", "Diabetes", "High blood pressure", "Heart disease", "Thyroid",
            "Diabetes & High blood pressure", "Diabetes & Heart disease",
            "Diabetes & Thyroid", "High blood pressure & Heart disease",
        ])

    predict_clicked = st.button("Predict Premium", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
left, right = st.columns([1, 1.3])

if predict_clicked:
    prediction, top_factors = predict(
        age=age, number_of_dependants=number_of_dependants, income_lakhs=income_lakhs,
        genetical_risk=genetical_risk, insurance_plan=insurance_plan, gender=gender,
        region=region, marital_status=marital_status, bmi_category=bmi_category,
        smoking_status=smoking_status, employment_status=employment_status,
        medical_history=medical_history,
    )
    segment = "Young (≤25)" if age <= 25 else "Standard (26+)"

    with left:
        st.markdown(f"""
        <div class="result-card">
            <div class="label">Estimated Annual Premium</div>
            <div class="amount">₹{prediction:,}</div>
            <div class="label">≈ ₹{prediction // 12:,} / month · {segment} segment</div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.subheader("What's driving this estimate")
        st.caption(
            "Top factors by influence on the prediction."
            if age <= 25 else
            "General factors this model weighs most (XGBoost — not row-specific)."
        )
        max_abs = max(abs(v) for _, v in top_factors) or 1
        for label, value in top_factors:
            direction = "🔺" if value > 0 else ("🔻" if value < 0 else "▪️")
            st.progress(float(min(abs(value) / max_abs, 1.0)), text=f"{direction} {label}")
else:
    with left:
        st.info("Fill in the details on the left and click **Predict Premium**.")
    with right:
        st.empty()

st.divider()
st.caption("Segmented Linear Regression (age ≤25) / XGBoost (age 26+) trained on historical premium data.")
