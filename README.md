---
title: Energy Consumption Predictor
emoji: ⚡
colorFrom: yellow
colorTo: red
sdk: streamlit
app_file: app.py
pinned: false
---

# ⚡ Household Energy Consumption Predictor

Predicts household **global active power (kW)** with a Random Forest model and estimates the electricity bill. Includes a Streamlit web app.

## Features
- Data cleaning (missing `?` values, interpolation, datetime features)
- Random Forest regression (MAE and R² reported)
- Feature importance and prediction plots
- Interactive Streamlit app with bill estimate (₹ per kWh)

## Dataset
[UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).
Download it, convert to CSV if needed, and save as `household_power_consumption.csv` in the project root (it is git-ignored because of its size).

## Project structure
```
├── app.py               # Streamlit app
├── train_model.py       # Cleans data, trains model, saves model.joblib + plots
├── model.joblib         # Trained model (generated)
├── requirements.txt
├── images/              # Generated plots
└── README.md
```

## Run locally
```bash
pip install -r requirements.txt
python train_model.py      # creates model.joblib
streamlit run app.py
```

## Results
![Prediction](images/prediction.png)
![Feature importance](images/feature_importance.png)

## Bill calculation
`Energy (kWh) = predicted power (kW) × hours of usage`
`Bill = Energy × rate per kWh`

## Deployment (Hugging Face Spaces)
This repo is ready for a Streamlit Space: create a Space with the **Streamlit** SDK and push these files, including `model.joblib`.
See the steps in the project guide.

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Streamlit
