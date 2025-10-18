# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")
st.title("Customer Churn Prediction")

# 0) Make sure model file exists
MODEL_PATH = "churn_model_with_columns.pkl"
if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: {MODEL_PATH}. Run training script first.")
    st.stop()

# 1) Load saved model + columns
model_info = joblib.load(MODEL_PATH)
model = model_info['model']
feature_columns = model_info['columns']   # list of column names used during training

st.write("Model expects features:", feature_columns)

# 2) Collect user inputs — create variables matching your features
# Adjust these inputs so there is one variable for each feature the model expects.
# Example for features: ['Age','Gender','Tenure','Usage Frequency', ...]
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

# 3) Encode categorical inputs exactly as you did during training
# IMPORTANT: This encoding must match training encoding (LabelEncoder or mapping you used)
gender_enc = 1 if gender == "Male" else 0

# Use the same mapping you used when training the model:
# Example mapping used earlier in training: Basic->0, Standard->1, Premium->2
sub_map = {"Basic": 0, "Standard": 1, "Premium": 2}
contract_map = {"Monthly": 0, "Quarterly": 1, "Annual": 2}

subscription_type_enc = sub_map[subscription_type]
contract_length_enc = contract_map[contract_length]

# 4) Create a DataFrame with the same columns and order as training
# Build a dict with candidate values then reindex to feature_columns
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

# Convert to DataFrame (one row)
input_df = pd.DataFrame([input_dict])

# Ensure every expected column exists (if some feature was one-hot during training, handle that)
# If training used simple label encoding (as above), reindexing works:
for col in feature_columns:
    if col not in input_df.columns:
        # Add missing column with zeros (conservative default)
        input_df[col] = 0

# Reorder columns exactly as in training
input_df = input_df[feature_columns]

st.write("Input for model (ordered):")
st.write(input_df)

# 5) Predict
if st.button("Predict"):
    try:
        prediction = model.predict(input_df)
        prob = None
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(input_df)[:, 1][0]  # probability of churn class
        if prediction[0] == 1:
            st.error(f"⚠️ Customer likely to CHURN. Probability: {prob:.2%}" if prob is not None else "⚠️ Likely to CHURN")
        else:
            st.success(f"✅ Customer likely to STAY. Probability: {prob:.2%}" if prob is not None else "✅ Likely to STAY")
    except Exception as e:
        st.error("Prediction failed: " + str(e))
