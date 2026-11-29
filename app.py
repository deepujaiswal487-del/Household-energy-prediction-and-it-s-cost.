"""Streamlit app: predict household energy consumption and estimate the bill."""
import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Energy Consumption Predictor", page_icon="⚡")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


if not os.path.exists("model.joblib"):
    st.error("model.joblib not found. Run `python train_model.py` locally and upload model.joblib to this Space.")
    st.stop()

artifact = load_model()
model, features = artifact["model"], artifact["features"]

st.title("⚡ Household Energy Consumption Predictor")
st.caption("Random Forest model trained on the UCI Household Power Consumption dataset.")

col1, col2 = st.columns(2)
with col1:
    reactive = st.number_input("Global reactive power (kW)", 0.0, 2.0, 0.1, 0.01)
    voltage = st.number_input("Voltage (V)", 200.0, 260.0, 240.0, 0.1)
    intensity = st.number_input("Global intensity (A)", 0.0, 50.0, 4.0, 0.1)
    hour = st.slider("Hour", 0, 23, 12)
with col2:
    sm1 = st.number_input("Sub metering 1 (Wh)", 0.0, 100.0, 0.0, 1.0)
    sm2 = st.number_input("Sub metering 2 (Wh)", 0.0, 100.0, 0.0, 1.0)
    sm3 = st.number_input("Sub metering 3 (Wh)", 0.0, 100.0, 0.0, 1.0)
    day = st.slider("Day", 1, 31, 15)
    month = st.slider("Month", 1, 12, 6)

st.subheader("Bill settings")
rate = st.number_input("Rate per unit (₹/kWh)", 0.0, 50.0, 6.0, 0.5)
hours_used = st.number_input("Hours of usage at this power level", 0.1, 744.0, 1.0, 0.5)

if st.button("Predict"):
    row = pd.DataFrame([{
        "Global_reactive_power": reactive, "Voltage": voltage,
        "Global_intensity": intensity, "Sub_metering_1": sm1,
        "Sub_metering_2": sm2, "Sub_metering_3": sm3,
        "hour": hour, "day": day, "month": month,
    }])[features]

    power_kw = model.predict(row)[0]
    units_kwh = power_kw * hours_used   # kW x hours = kWh
    bill = units_kwh * rate

    st.metric("Predicted active power", f"{power_kw:.3f} kW")
    st.metric("Energy used", f"{units_kwh:.3f} kWh")
    st.metric("Estimated bill", f"₹ {bill:.2f}")
