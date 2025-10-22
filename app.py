import streamlit as st
import pandas as pd
import joblib

# Load regression pipeline
pipeline = joblib.load("flight_pipeline.pkl")

st.set_page_config(page_title="✈️ Flight Delay Predictor", page_icon="🛫", layout="centered")
st.title("✈️ Flight Delay Prediction App")
st.write("Predict the expected **arrival delay in minutes** using machine learning.")

st.sidebar.header("📊 Model Info")
st.sidebar.write("**Model:** Random Forest Regressor")
st.sidebar.write("**Developer:** AVINASH, MATHESH, ABHINAYA, GERIN")

st.header("Enter Flight Details")

# Updated input ranges
dep_delay = st.number_input("Departure Delay (minutes)", 0, 180, 10)
carrier_delay = st.number_input("Carrier Delay (minutes)", 0, 60, 5)
weather_delay = st.number_input("Weather Delay (minutes)", 0, 120, 0)
nas_delay = st.number_input("NAS Delay (minutes)", 0, 60, 0)
security_delay = st.number_input("Security Delay (minutes)", 0, 90, 0)
late_aircraft_delay = st.number_input("Late Aircraft Delay (minutes)", 0, 180, 0)
distance = st.number_input("Flight Distance (miles)", 50, 3000, 800)

origin = st.text_input("Origin Airport Code", "ATL")
dest = st.text_input("Destination Airport Code", "JFK")
carrier = st.text_input("Carrier Code", "DL")

if st.button("Predict Delay (minutes)"):
    input_dict = {
        'dep_delay': dep_delay,
        'carrier_delay': carrier_delay,
        'weather_delay': weather_delay,
        'nas_delay': nas_delay,
        'security_delay': security_delay,
        'late_aircraft_delay': late_aircraft_delay,
        'distance': distance,
        'origin': origin,
        'dest': dest,
        'carrier': carrier
    }

    input_df = pd.DataFrame([input_dict])
    # Keep only columns used in training
    used_features = []
    for _, _, cols in pipeline.named_steps['preprocessor'].transformers_:
        used_features.extend(cols)
    input_df = input_df[[col for col in used_features if col in input_df.columns]]

    prediction = pipeline.predict(input_df)[0]

    # Categorize delay
    if prediction < 15:
        status = "On Time ✅"
    elif prediction < 60:
        status = "Slightly Delayed ⏱️"
    elif prediction < 180:
        status = "Moderately Delayed ⏰"
    else:
        status = "Severely Delayed 🚨"

    st.divider()
    st.subheader("🧾 Prediction Result")
    st.success(f"Estimated Arrival Delay: {prediction:.1f} minutes — {status}")
