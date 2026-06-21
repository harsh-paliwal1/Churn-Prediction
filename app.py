# Gender -> 1 Female  0 Male
# Churn -> 1 Yes 0 No
# Scaler exported as scaler_fixed.pkl
# Model exported as model_fixed.pkl
# Feature order: 'Age', 'Gender', 'Tenure', 'MonthlyCharges'

import streamlit as st
import joblib
import numpy as np
import pandas as pd

scaler = joblib.load("scaler_fixed.pkl")
model = joblib.load("model_fixed.pkl")

st.title("Churn Prediction App")
st.divider()
st.write("Please enter the values and hit the predict button for getting a prediction.")
st.divider()

age = st.number_input("Enter Age", min_value=10, max_value=100, value=30)
tenure = st.number_input("Enter Tenure (months)", min_value=0, max_value=130, value=10)
monthlycharge = st.number_input("Enter Monthly Charge", min_value=30, max_value=150, value=50)
gender = st.selectbox("Select Gender", ["Male", "Female"])

st.divider()

predict_button = st.button("Predict!")

st.divider()

if predict_button:
    gender_encoded = 1 if gender == "Female" else 0

    # Pass as DataFrame to match how scaler was trained (fixes the feature names warning)
    X = pd.DataFrame(
        [[age, gender_encoded, tenure, monthlycharge]],
        columns=["Age", "Gender", "Tenure", "MonthlyCharges"]
    )

    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0]

    predicted_label = "Yes" if prediction == 1 else "No"

    if prediction == 1:
        st.error(f"🔴 Predicted Churn: **{predicted_label}**")
    else:
        st.success(f"🟢 Predicted Churn: **{predicted_label}**")

    st.write(f"Confidence — No: `{probability[0]*100:.1f}%` | Yes: `{probability[1]*100:.1f}%`")

else:
    st.write("Please enter the values and use the Predict button.")
