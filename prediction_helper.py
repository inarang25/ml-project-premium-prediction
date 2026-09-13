import pandas as pd
from joblib import load

# ---------------------------------------------------------------------------
# Load the artifacts that were exported from the notebooks.
# ---------------------------------------------------------------------------
model_young = load("artifacts/model_young.joblib")
model_rest = load("artifacts/model_rest.joblib")
scaler_young = load("artifacts/scaler_young.joblib")   # {'scaler': MinMaxScaler, 'cols_to_scale': [...]}
scaler_rest = load("artifacts/scaler_rest.joblib")

# Final column order each model expects (captured from model.feature_names_in_)
MODEL_FEATURES = [
    'age', 'number_of_dependants', 'income_lakhs', 'insurance_plan',
    'genetical_risk', 'normalized_risk_score', 'gender_Male',
    'region_Northwest', 'region_Southeast', 'region_Southwest',
    'marital_status_Unmarried', 'bmi_category_Obesity',
    'bmi_category_Overweight', 'bmi_category_Underweight',
    'smoking_status_Occasional', 'smoking_status_Regular',
    'employment_status_Salaried', 'employment_status_Self-Employed'
]

# Same lookup used in the notebooks to build total_risk_score
RISK_SCORES = {
    "diabetes": 6,
    "heart disease": 8,
    "high blood pressure": 6,
    "thyroid": 5,
    "no disease": 0,
    "none": 0,
}
# Max possible total_risk_score across the training data (diabetes/high blood
# pressure [6] + heart disease [8] = 14). Used to reproduce the normalization
# done in the notebooks without needing the full training set at inference time.
MAX_RISK_SCORE = 14
MIN_RISK_SCORE = 0


def calculate_normalized_risk(medical_history: str) -> float:
    diseases = medical_history.lower().split(" & ")
    total_risk_score = sum(RISK_SCORES.get(d.strip(), 0) for d in diseases)
    normalized = (total_risk_score - MIN_RISK_SCORE) / (MAX_RISK_SCORE - MIN_RISK_SCORE)
    return normalized


def _income_level_from_lakhs(income_lakhs: float) -> int:
    # Mirrors the income_level bucket mapping used during training:
    # {'<10L':1, '10L - 25L':2, '25L - 40L':3, '> 40L':4}
    if income_lakhs < 10:
        return 1
    elif income_lakhs < 25:
        return 2
    elif income_lakhs < 40:
        return 3
    else:
        return 4


def _build_feature_row(
    age, number_of_dependants, income_lakhs, genetical_risk,
    insurance_plan, gender, region, marital_status, bmi_category,
    smoking_status, employment_status, medical_history,
):
    insurance_plan_map = {"Bronze": 1, "Silver": 2, "Gold": 3}

    row = {
        "age": age,
        "number_of_dependants": number_of_dependants,
        "income_lakhs": income_lakhs,
        "income_level": _income_level_from_lakhs(income_lakhs),
        "insurance_plan": insurance_plan_map[insurance_plan],
        "genetical_risk": genetical_risk,
        "normalized_risk_score": calculate_normalized_risk(medical_history),
        "gender_Male": 1 if gender == "Male" else 0,
        "region_Northwest": 1 if region == "Northwest" else 0,
        "region_Southeast": 1 if region == "Southeast" else 0,
        "region_Southwest": 1 if region == "Southwest" else 0,
        "marital_status_Unmarried": 1 if marital_status == "Unmarried" else 0,
        "bmi_category_Obesity": 1 if bmi_category == "Obesity" else 0,
        "bmi_category_Overweight": 1 if bmi_category == "Overweight" else 0,
        "bmi_category_Underweight": 1 if bmi_category == "Underweight" else 0,
        "smoking_status_Occasional": 1 if smoking_status == "Occasional" else 0,
        "smoking_status_Regular": 1 if smoking_status == "Regular" else 0,
        "employment_status_Salaried": 1 if employment_status == "Salaried" else 0,
        "employment_status_Self-Employed": 1 if employment_status == "Self-Employed" else 0,
    }
    return pd.DataFrame([row])


FRIENDLY_LABELS = {
    'age': 'Age', 'number_of_dependants': 'Dependants', 'income_lakhs': 'Income',
    'insurance_plan': 'Insurance Plan', 'genetical_risk': 'Genetical Risk',
    'normalized_risk_score': 'Medical History', 'gender_Male': 'Gender: Male',
    'region_Northwest': 'Region: Northwest', 'region_Southeast': 'Region: Southeast',
    'region_Southwest': 'Region: Southwest', 'marital_status_Unmarried': 'Marital Status: Unmarried',
    'bmi_category_Obesity': 'BMI: Obesity', 'bmi_category_Overweight': 'BMI: Overweight',
    'bmi_category_Underweight': 'BMI: Underweight', 'smoking_status_Occasional': 'Smoking: Occasional',
    'smoking_status_Regular': 'Smoking: Regular', 'employment_status_Salaried': 'Employment: Salaried',
    'employment_status_Self-Employed': 'Employment: Self-Employed',
}


def predict(
    age, number_of_dependants, income_lakhs, genetical_risk,
    insurance_plan, gender, region, marital_status, bmi_category,
    smoking_status, employment_status, medical_history,
):
    """Returns (predicted_premium, top_factors) where top_factors is a list of
    (friendly_label, signed_contribution) tuples, sorted by |contribution|.
    Contributions are only meaningful for the young/LinearRegression segment;
    for the rest/XGBoost segment we fall back to the model's global feature
    importances (not row-specific, but still a useful "what matters" signal).
    """
    df = _build_feature_row(
        age, number_of_dependants, income_lakhs, genetical_risk,
        insurance_plan, gender, region, marital_status, bmi_category,
        smoking_status, employment_status, medical_history,
    )

    # Pick the right segment's model + scaler, exactly like the notebooks split
    # premiums.xlsx into premiums_young.xlsx (age<=25) and premiums_rest.xlsx (age>25).
    if age <= 25:
        model, scaler_info = model_young, scaler_young
    else:
        model, scaler_info = model_rest, scaler_rest

    scaler, cols_to_scale = scaler_info["scaler"], scaler_info["cols_to_scale"]
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])

    # Drop income_level - it was only needed to fit the scaler correctly,
    # the model itself was trained without it (dropped for high VIF).
    X = df[MODEL_FEATURES]

    prediction = model.predict(X)

    if hasattr(model, "coef_"):
        contributions = X.iloc[0].values * model.coef_
        pairs = list(zip(MODEL_FEATURES, contributions))
    else:
        pairs = list(zip(MODEL_FEATURES, model.feature_importances_))

    pairs = [(FRIENDLY_LABELS.get(f, f), v) for f, v in pairs]
    top_factors = sorted(pairs, key=lambda p: abs(p[1]), reverse=True)[:5]

    return int(prediction[0]), top_factors
