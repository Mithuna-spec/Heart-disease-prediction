import streamlit as st
import numpy as np
import pandas as pd
import os
import joblib

# ===== Load model & scaler =====
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

model_path = os.path.join(BASE_DIR, 'models', 'model.pkl')
scaler_path = os.path.join(BASE_DIR, 'models', 'scaler.pkl')
columns_path = os.path.join(BASE_DIR, 'models', 'columns.pkl')

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

if os.path.exists(columns_path):
    columns = joblib.load(columns_path)
else:
    columns = None

# ===== UI =====
st.title("Heart Disease Prediction System")
st.warning("This is a machine learning prediction tool, not a medical diagnosis.")
st.info("Fill all details.")

st.header("Patient Details")

# ===== Inputs (editable) =====
age = st.number_input("Age (years)", 1, 100, 50, step=1)

sex = st.selectbox(
    "Sex",
    ["M", "F"],
    help="M = Male, F = Female"
)

resting_bp = st.number_input(
    "Resting Blood Pressure (mm Hg)",
    80, 200, 120, step=1,
    help="Blood pressure when patient is at rest"
)

chol = st.number_input(
    "Cholesterol (mg/dL)",
    100, 600, 200, step=1,
    help="Serum cholesterol level"
)

max_hr = st.number_input(
    "Maximum Heart Rate Achieved",
    60, 220, 150, step=1,
    help="Maximum heart rate during exercise"
)

oldpeak = st.number_input(
    "Oldpeak (ST Depression)",
    0.0, 6.0, 1.0, step=0.1,
    help="ST depression induced by exercise (higher = higher risk)"
)

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["ATA", "NAP", "ASY", "TA"],
    help="""
ATA = Atypical Angina  
NAP = Non-Anginal Pain  
ASY = Asymptomatic (no pain)  
TA  = Typical Angina
"""
)

ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"],
    help="""
Normal = Normal ECG  
ST = ST-T wave abnormality  
LVH = Left Ventricular Hypertrophy
"""
)

angina = st.selectbox(
    "Exercise-Induced Angina",
    ["Y", "N"],
    help="Y = Yes (pain during exercise), N = No"
)

slope = st.selectbox(
    "ST Segment Slope",
    ["Up", "Flat", "Down"],
    help="""
Up = Upsloping (normal)  
Flat = Flat (risk indicator)  
Down = Downsloping (high risk)
"""
)

# ===== Convert inputs =====
sex = 1 if sex == "M" else 0
angina = 1 if angina == "Y" else 0

input_dict = {
    'Age': age,
    'Sex': sex,
    'RestingBP': resting_bp,
    'Cholesterol': chol,
    'MaxHR': max_hr,
    'Oldpeak': oldpeak,

    'ChestPainType_ATA': 1 if chest_pain == "ATA" else 0,
    'ChestPainType_NAP': 1 if chest_pain == "NAP" else 0,
    'ChestPainType_TA': 1 if chest_pain == "TA" else 0,

    'RestingECG_Normal': 1 if ecg == "Normal" else 0,
    'RestingECG_ST': 1 if ecg == "ST" else 0,

    'ExerciseAngina_Y': angina,

    'ST_Slope_Flat': 1 if slope == "Flat" else 0,
    'ST_Slope_Up': 1 if slope == "Up" else 0
}

input_df = pd.DataFrame([input_dict])

# ===== Match training columns =====
if columns is not None:
    input_df = input_df.reindex(columns=columns, fill_value=0)

# ===== Prediction =====
if st.button("Predict"):

    input_scaled = scaler.transform(input_df)
    result = model.predict(input_scaled)[0]

    st.subheader("Result")

    if result == 1:
        st.error("High Risk of Heart Disease")
    else:
        st.success("Low Risk of Heart Disease")