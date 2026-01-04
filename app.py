import streamlit as st
import pandas as pd
import pickle

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("heart_disease_model.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

st.set_page_config(page_title="Heart Disease Prediction", layout="centered")

st.title("❤️ Heart Disease Prediction")
st.caption("A simple ML-based health risk checker")

st.divider()

# ---------------- USER INPUT (CLEAN UI) ----------------
age = st.slider("Age", 18, 100, 45)

sex = st.radio(
    "Gender",
    ["Male", "Female"],
    horizontal=True
)

chest_pain = st.selectbox(
    "Chest Pain Type",
    [
        "Typical Angina",
        "Atypical Angina",
        "Non-anginal Pain",
        "Asymptomatic"
    ]
)

bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)

max_hr = st.number_input("Maximum Heart Rate Achieved", 60, 220, 150)

exercise_angina = st.radio(
    "Chest Pain During Exercise?",
    ["Yes", "No"],
    horizontal=True
)

st.divider()

# ---------------- MAP USER INPUT TO MODEL VALUES ----------------
sex_val = 1 if sex == "Male" else 0

cp_map = {
    "Typical Angina": 0,
    "Atypical Angina": 1,
    "Non-anginal Pain": 2,
    "Asymptomatic": 3
}

exang_val = 1 if exercise_angina == "Yes" else 0

# default values for less critical medical features
input_dict = {
    "age": age,
    "sex": sex_val,
    "cp": cp_map[chest_pain],
    "trestbps": bp,
    "chol": chol,
    "fbs": 0,
    "restecg": 1,
    "thalach": max_hr,
    "exang": exang_val,
    "oldpeak": 1.0,
    "slope": 1,
    "ca": 0,
    "thal": 2
}

input_df = pd.DataFrame([input_dict], columns=features)

if st.button("Check Heart Disease Risk ❤️"):
    proba = model.predict_proba(input_df)[0][1]  # probability of disease
    risk_percent = proba * 100

    st.write(f"### Risk Probability: {risk_percent:.2f}%")

    if proba >= 0.40:   # medical-safe threshold
        st.error("⚠️ High Risk of Heart Disease Detected")
        st.info("Please consult a medical professional.")
    else:
        st.success("✅ Low Risk of Heart Disease")
        st.info("Maintain a healthy lifestyle and regular checkups.")
