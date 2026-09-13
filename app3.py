import streamlit as st
from prediction_helper import predict

st.set_page_config(
    page_title="Premium Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Styling — compact spacing everywhere so the whole form fits one screen.
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .block-container { padding-top: 1.2rem; padding-bottom: 1rem; max-width: 1200px; }
    #MainMenu, footer, header { visibility: hidden; }

    .topbar { display: flex; justify-content: space-between; align-items: center;
              margin-bottom: 0.9rem; flex-wrap: wrap; gap: 0.8rem; }
    .topbar h1 { font-size: 1.35rem; margin: 0; color: #1B2430; }
    .topbar p { margin: 0.1rem 0 0 0; color: #6B7A8D; font-size: 0.82rem; }

    .result-pill {
        background: linear-gradient(135deg, #0F4C81 0%, #17A2B8 100%);
        border-radius: 14px; padding: 0.7rem 1.6rem; color: white; text-align: right;
        min-width: 260px;
    }
    .result-pill .amount { font-size: 1.9rem; font-weight: 700; line-height: 1.1; }
    .result-pill .sub { font-size: 0.75rem; opacity: 0.85; }

    .section-label { font-size: 0.78rem; font-weight: 600; color: #6B7A8D;
                      text-transform: uppercase; letter-spacing: 0.05em; margin: 0.6rem 0 0.3rem 0; }

    div[data-testid="stVerticalBlock"] > div { gap: 0.4rem; }
    .stSlider, .stSelectbox, .stRadio, .stNumberInput { margin-bottom: -0.6rem; }

    .plan-card { border: 1.5px solid #E3E8EF; border-radius: 10px; padding: 0.5rem 0.7rem;
                 font-size: 0.78rem; color: #5B6B7C; text-align: center; }
    .plan-card b { color: #1B2430; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

GENETIC_RISK_LABELS = {
    "No known family history": 0,
    "Minor history (one distant relative)": 1,
    "One immediate family member affected": 2,
    "Multiple family members affected": 3,
    "Strong hereditary pattern": 4,
    "Severe / several hereditary conditions": 5,
}

# ---------------------------------------------------------------------------
# Top bar: title + live result, side by side, always visible without scrolling
# ---------------------------------------------------------------------------
header_col, result_col = st.columns([2, 1])
with header_col:
    st.markdown("""
    <div class="topbar">
        <div><h1>🩺 Health Insurance Premium Estimator</h1>
        <p>Adjust your details — your estimate updates instantly.</p></div>
    </div>
    """, unsafe_allow_html=True)

result_placeholder = result_col.empty()

st.divider()

# ---------------------------------------------------------------------------
# Inputs — dense grid, no sidebar, no scrolling
# ---------------------------------------------------------------------------
r1 = st.columns(4)
age = r1[0].slider("Age", 18, 100, 30)
gender = r1[1].selectbox("Gender", ["Male", "Female"])
marital_status = r1[2].selectbox("Marital Status", ["Unmarried", "Married"])
number_of_dependants = r1[3].slider("Dependants", 0, 10, 0)

r2 = st.columns(4)
income_lakhs = r2[0].slider("Annual Income (₹ Lakhs)", 1, 100, 10)
employment_status = r2[1].selectbox("Employment", ["Salaried", "Self-Employed", "Freelancer"])
region = r2[2].selectbox("Region", ["Northeast", "Northwest", "Southeast", "Southwest"])
bmi_category = r2[3].selectbox("BMI Category", ["Normal", "Overweight", "Obesity", "Underweight"])

r3 = st.columns(4)
smoking_status = r3[0].selectbox("Smoking Status", ["No Smoking", "Occasional", "Regular"])
medical_history = r3[1].selectbox("Medical History", [
    "No Disease", "Diabetes", "High blood pressure", "Heart disease", "Thyroid",
    "Diabetes & High blood pressure", "Diabetes & Heart disease",
    "Diabetes & Thyroid", "High blood pressure & Heart disease",
])
genetic_risk_label = r3[2].selectbox(
    "Genetic Risk", list(GENETIC_RISK_LABELS.keys()),
    help="Reflects hereditary/family health history. Not sure? Choose 'No known family history'.",
)
genetical_risk = GENETIC_RISK_LABELS[genetic_risk_label]

insurance_plan = r3[3].radio(
    "Insurance Plan", ["Bronze", "Silver", "Gold"], horizontal=True,
    help=(
        "Bronze: hospitalization cover only, lowest premium.\n\n"
        "Silver: hospitalization + daycare procedures & diagnostics.\n\n"
        "Gold: comprehensive — adds OPD, annual checkups, higher sum insured."
    ),
)

plan_cols = st.columns(3)
plan_info = {
    "Bronze": "Hospitalization only",
    "Silver": "+ Daycare & diagnostics",
    "Gold": "+ OPD, checkups, higher cover",
}
for col, (plan, desc) in zip(plan_cols, plan_info.items()):
    marker = "●" if insurance_plan == plan else "○"
    col.markdown(f'<div class="plan-card">{marker} <b>{plan}</b><br>{desc}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Live prediction — recomputes on every interaction, no button needed
# ---------------------------------------------------------------------------
prediction, _ = predict(
    age=age, number_of_dependants=number_of_dependants, income_lakhs=income_lakhs,
    genetical_risk=genetical_risk, insurance_plan=insurance_plan, gender=gender,
    region=region, marital_status=marital_status, bmi_category=bmi_category,
    smoking_status=smoking_status, employment_status=employment_status,
    medical_history=medical_history,
)

result_placeholder.markdown(f"""
<div class="result-pill">
    <div class="sub">ESTIMATED ANNUAL PREMIUM</div>
    <div class="amount">₹{prediction:,}</div>
    <div class="sub">≈ ₹{prediction // 12:,} / month</div>
</div>
""", unsafe_allow_html=True)
