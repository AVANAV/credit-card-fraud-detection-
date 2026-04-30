import streamlit as st
import joblib
import pandas as pd
import numpy as np

# --- 1. Load Model and Scaler ---
# Assumes 'random_forest_model.joblib' and 'scaler.joblib' are in the same directory
try:
    model = joblib.load('random_forest_model.joblib')
    scaler = joblib.load('scaler.joblib')
    st.success("Deployment assets loaded successfully!")
except Exception as e:
    st.error(f"Error loading model or scaler. Ensure files are in the same folder: {e}")
    st.stop()


# --- 2. Streamlit UI Setup ---
st.title("Credit Card Fraud Detection Prototype")
st.markdown("---")
st.header("Transaction Features Input")

# MODIFIED: Single Text Area for V1-V28 for efficient input
st.subheader("Anonymized Features (V1-V28)")
st.caption("Paste all 28 V-feature values (V1 through V28) here, separated by commas or spaces.")

v_input_string = st.text_area(
    "V1 through V28",
    height=150,
    # Provides a default value for easy testing (28 zeros)
    value="0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0" 
)

# Input fields for Time and Amount
st.markdown("---")
st.subheader("Time and Amount")
col3, col4 = st.columns(2)
time_input = col3.number_input("Transaction Time (Seconds since first transaction)", value=0.0, step=1.0)
amount_input = col4.number_input("Transaction Amount ($)", value=10.0, step=0.1)

# --- 3. Prediction Logic (FINAL 29-FEATURE FIX - ST.STOP()) ---
if st.button("Predict Fraud Status"):
    
    # 1. --- Parse V-features from text area ---
    try:
        # Get 28 V-values
        v_values = [float(x.strip()) for x in v_input_string.replace(',', ' ').split() if x.strip()]
    except ValueError:
        st.error("Error: Please ensure all V-feature values are valid numbers.")
        st.stop() # Use st.stop() instead of return
    
    # Validation Check: Must have 28 V-features
    if len(v_values) != 28:
        st.error(f"Error: Found {len(v_values)} V-features. Expected 28. Check your copy/paste.")
        st.stop() # Use st.stop() instead of return

    st.markdown("DEBUG: 1. Input parsing passed.") 
    
    # 2. Define the exact order the MODEL expects: V1...V28, Amount (29 total)
    model_feature_order = [f'V{i}' for i in range(1, 29)] + ['Amount']
    
    # 3. Collect input values into a single list, ORDERED correctly:
    # Combine the 28 V's and the Amount
    input_values_ordered = v_values + [amount_input] 
    
    # 4. Create the main DataFrame for the MODEL (29 features)
    input_data = pd.DataFrame([input_values_ordered], columns=model_feature_order)
    
    st.markdown("DEBUG: 2. DataFrame created.") 
    
    # 5. Rescale Amount ONLY (scaler was trained on only Amount in the final asset generation)
    # We select the 'Amount' column.
    amount_df = input_data[['Amount']].copy()
    scaled_values = scaler.transform(amount_df)
    
    st.markdown("DEBUG: 3. Scaling completed.") 
    
    # Put the scaled value back into the main DataFrame
    input_data['Amount'] = scaled_values[:, 0]
    
    # 6. Prediction
    # The model should now receive a 29-column DataFrame perfectly matching its training.
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)
    
    st.markdown("DEBUG: 4. Prediction successful.") 
    
    # 7. Display Results
    st.markdown("---")
    st.markdown("## Prediction Result")
    
    if prediction[0] == 0:
        st.success(f"**Status: NON-FRAUDULENT**")
        st.info(f"Confidence: {prediction_proba[0][0]*100:.2f}%")
    else:
        st.error(f"**Status: FRAUDULENT** (High Risk)")
        st.info(f"Confidence: {prediction_proba[0][1]*100:.2f}%")