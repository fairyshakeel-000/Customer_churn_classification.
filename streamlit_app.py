# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")
st.title("📊 Customer Churn Prediction App")

# 0) Load model file
MODEL_PATH = "churn_model.pkl"
if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: {MODEL_PATH}. Please upload it to the repo.")
    st.stop()

# Load saved model
model = joblib.load(MODEL_PATH)

# Define the same feature names used during training
feature_columns = [
    'Age', 'Gender', 'Tenure', 'Usage Frequency',
    'Support Calls', 'Payment Delay', 'Subscription Type',
    'Contract Length', 'Total Spend', 'Last Interaction'
]

st.write("Model expects features:")
st.write(feature_columns)

# 1) Collect user inputs
age = st.number_input("Age", min_value=18, max_value=120, value=30)
gender = st.selectbox("Gender", ["Male", "Female"])
tenure = st.number_input("Tenure (months)", min_value=0, max_value=240, value=12)
usage = st.number_input("Usage Frequency", min_value=0, max_value=100, value=10)
support_calls = st.number_input("Support Calls", min_value=0, max_value=100, value=1)
payment_delay = st.number_input("Payment Delay (days)", min_value=0, max_value=365, value=0)
subscription_type = st.selectbox("Subscription Type", ["Basic", "Standard", "Premium"])
contract_length = st.selectbox("Contract Length", ["Monthly", "Quarterly", "Annual"])
total_spend = st.number_input("Total Spend", min_value=0.0, value=500.0)
last_interaction = st.number_input("Last Interaction (days ago)", min_value=0, value=10)

# 2) Encode categorical inputs
gender_enc = 1 if gender == "Male" else 0
sub_map = {"Basic": 0, "Standard": 1, "Premium": 2}
contract_map = {"Monthly": 0, "Quarterly": 1, "Annual": 2}

subscription_type_enc = sub_map[subscription_type]
contract_length_enc = contract_map[contract_length]

# 3) Create DataFrame for model input
input_dict = {
    'Age': age,
    'Gender': gender_enc,
    'Tenure': tenure,
    'Usage Frequency': usage,
    'Support Calls': support_calls,
    'Payment Delay': payment_delay,
    'Subscription Type': subscription_type_enc,
    'Contract Length': contract_length_enc,
    'Total Spend': total_spend,
    'Last Interaction': last_interaction
}

input_df = pd.DataFrame([input_dict])
input_df = input_df[feature_columns]  # ensure correct column order

st.write("Input data for model:")
st.write(input_df)

# 4) Predict
if st.button("Predict"):
    try:
        prediction = model.predict(input_df)
        prob = None
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(input_df)[:, 1][0]

        if prediction[0] == 1:
            st.error(f"⚠️ Customer likely to CHURN. Probability: {prob:.2%}" if prob is not None else "⚠️ Likely to CHURN")
        else:
            st.success(f"✅ Customer likely to STAY. Probability: {prob:.2%}" if prob is not None else "✅ Likely to STAY")

    except Exception as e:
        st.error("Prediction failed: " + str(e))


