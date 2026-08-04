import streamlit as st
import pandas as pd
import xgboost as xgb
import pickle
import numpy as np
from datetime import datetime

# 1. Page Configuration and Layout
st.set_page_config(
    page_title="Sticker Sales Forecasting App", 
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.title("📊 Sticker Sales Forecasting Application")
st.write("CIS6005 Assignment - Predictive Analytics Interface")
st.markdown("---")

# 2. Optimized Model Artifact Loading
@st.cache_resource
def load_model_artifacts():
    # Load the trained XGBoost model using the UBJ binary format
    model = xgb.Booster()
    model.load_model("model.ubj")
    
    # Load the preserved feature column sequence
    with open("model_columns.pkl", "rb") as f:
        model_features = pickle.load(f)
        
    return model, model_features

# Execution wrapper to handle loading safety
try:
    bst, model_features = load_model_artifacts()
    st.success("✅ Machine Learning Model Loaded Successfully!")
except Exception as e:
    st.error(f"❌ Error loading model artifacts: {e}")

st.markdown("### Make a New Prediction")

# 3. User Interface (UI) Input Panel
input_date = st.date_input("Select Target Date", datetime(2017, 1, 1))
country = st.selectbox("Select Target Country", ["Canada", "Finland", "Italy", "Kenya", "Norway", "Singapore"])
store = st.selectbox("Select Retail Store", ["KaggleMart", "KaggleRama"])
product = st.selectbox("Select Product Line", ["Kaggle Mug", "Kaggle Hat", "Kaggle Sticker"])

# 4. Feature Pipeline & Inference Logic
if st.button("🔮 Forecast Sticker Sales"):
    # Convert the raw user input date into standard pandas datetime format
    date_parsed = pd.to_datetime(input_date)
    
    # Extract temporal micro-features matching the training environment
    input_data = {
        'year': date_parsed.year,
        'month': date_parsed.month,
        'day': date_parsed.day,
        'dayofweek': date_parsed.dayofweek,
    }
    
    # Dynamic One-Hot Encoding mapping against saved feature layout
    for col in model_features:
        if col not in input_data:
            input_data[col] = 0
            
    # Activate structural columns based on the UI dropdown selection state
    if f"country_{country}" in input_data: 
        input_data[f"country_{country}"] = 1
    if f"store_{store}" in input_data: 
        input_data[f"store_{store}"] = 1
    if f"product_{product}" in input_data: 
        input_data[f"product_{product}"] = 1
    
    # Structure data into a Pandas DataFrame and realign column indices
    input_df = pd.DataFrame([input_data])[model_features]
    
    # Transform into an optimized DMatrix structure required by XGBoost booster
    dmatrix = xgb.DMatrix(input_df)
    
    # Execute batch mathematical inference (Log-scaled output)
    raw_prediction = bst.predict(dmatrix)[0]
    
    # Inverse log transformation to map back to original real-world retail scale
    prediction = np.expm1(raw_prediction)
    
    # 5. Output Results Rendering
    st.markdown("---")
    st.metric(
        label=f"Predicted Units Sold for {product}", 
        value=f"{int(round(prediction))} Units"
    )
    st.info(f"Target Destination: {store} in {country} on {input_date.strftime('%Y-%m-%d')}")