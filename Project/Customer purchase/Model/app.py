import streamlit as st
import pandas as pd
import joblib
import pickle
import json
from pathlib import Path

# Model file paths
PICKLE_MODEL_FILE = Path("best_model_pickle.pkl")
JOBLIB_MODEL_FILE = Path("best_model_joblib.pkl")
METADATA_FILE = Path("model_metadata.json")
LABEL_ENCODER_FILE = Path("target_label_encoder.pkl")

st.set_page_config(page_title="Customer Purchase Predictor", layout="centered", page_icon="🛒")

@st.cache_resource
def load_model_and_meta():
    model = None
    label_enc = None
    metadata = None
    load_err = None

    if PICKLE_MODEL_FILE.exists():
        try:
            with open(PICKLE_MODEL_FILE, "rb") as f:
                model = pickle.load(f)
        except Exception as e:
            load_err = e
    elif JOBLIB_MODEL_FILE.exists():
        try:
            model = joblib.load(JOBLIB_MODEL_FILE)
        except Exception as e:
            load_err = e
    else:
        load_err = FileNotFoundError("Neither best_model_pickle.pkl nor best_model_joblib.pkl found.")

    if LABEL_ENCODER_FILE.exists():
        try:
            label_enc = joblib.load(LABEL_ENCODER_FILE)
        except Exception:
            label_enc = None

    if METADATA_FILE.exists():
        try:
            with open(METADATA_FILE, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception:
            metadata = None

    return model, metadata, label_enc, load_err


model, metadata, label_enc, load_error = load_model_and_meta()

st.title("🛍️ Customer Purchase Prediction App")
st.markdown("Predict whether a customer is likely to **purchase again** based on demographic and behavioral data.")

if load_error:
    st.error(f"Error loading model: {load_error}")
    st.stop()

if model is None:
    st.error("Model not found. Please train it first using train.py.")
    st.stop()

# Input Form
with st.form("predict_form"):
    st.subheader("Enter Customer Details")
    c1, c2 = st.columns(2)
    with c1:
        Age = st.number_input("Age", min_value=0, max_value=120, value=30)
        AnnualIncome = st.number_input("Annual Income", min_value=0.0, value=50000.0, format="%.2f")
    with c2:
        Gender = st.selectbox("Gender (0 = Male, 1 = Female)", options=[0, 1])
        LoyaltyProgram = st.selectbox("Loyalty Program (0 = No, 1 = Yes)", options=[0, 1])
    DiscountsAvailed = st.number_input("Discounts Availed (0 to 1)", min_value=0.0, max_value=1.0, value=0.3, format="%.2f")

    submitted = st.form_submit_button("Predict Purchase Status")

if submitted:
    # Create input DataFrame
    input_df = pd.DataFrame([{
        "Age": Age,
        "AnnualIncome": AnnualIncome,
        "Gender": Gender,
        "LoyaltyProgram": LoyaltyProgram,
        "DiscountsAvailed": DiscountsAvailed
    }])

    st.write("Input data:")
    st.dataframe(input_df)

    try:
        # Prediction
        pred = model.predict(input_df)
        pred_label = pred[0]

        # Decode label if encoder exists
        try:
            if label_enc is not None:
                pred_label = label_enc.inverse_transform([int(pred_label)])[0]
        except Exception:
            pass

        # Display friendly message
        if pred_label in [1, "1", "Yes", "yes", "Y", "y", "True", True]:
            st.success("✅ The customer is **LIKELY TO PURCHASE AGAIN**.")
        else:
            st.warning("❌ The customer is **NOT LIKELY TO PURCHASE**.")

        st.write(f"**Model Prediction:** {pred_label}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
