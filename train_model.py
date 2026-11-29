"""Train the household energy consumption model and save it to model.joblib."""
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

DATA_PATH = "household_power_consumption.csv"
NUM_COLS = ["Global_active_power", "Global_reactive_power", "Voltage",
            "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]


def load_data(path: str) -> pd.DataFrame:
    data = pd.read_csv(path, low_memory=False)
    data.replace("?", np.nan, inplace=True)

    for col in NUM_COLS:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    dt = pd.to_datetime(data["Date"] + " " + data["Time"],
                        format="%d/%m/%Y %H:%M:%S", errors="coerce")
    data["hour"] = dt.dt.hour
    data["day"] = dt.dt.day
    data["month"] = dt.dt.month

    data = data.drop(columns=["Date", "Time"])
    data = data.interpolate().dropna()
    return data


def main():
    data = load_data(DATA_PATH)
    X = data.drop("Global_active_power", axis=1)
    y = data["Global_active_power"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # min_samples_leaf keeps the saved model small enough for GitHub (<100 MB)
    model = RandomForestRegressor(n_estimators=20, min_samples_leaf=10,
                                  n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("R2 :", r2_score(y_test, y_pred))

    # Save model + feature order
    joblib.dump({"model": model, "features": list(X.columns)},
                "model.joblib", compress=3)

    # Plots for the README
    plt.figure(figsize=(8, 4))
    plt.plot(y_test.values[:100], label="Actual")
    plt.plot(y_pred[:100], label="Predicted")
    plt.legend()
    plt.title("Energy Consumption Prediction")
    plt.xlabel("Samples")
    plt.ylabel("Global Active Power (kW)")
    plt.tight_layout()
    plt.savefig("images/prediction.png", dpi=120)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.barh(X.columns, model.feature_importances_)
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig("images/feature_importance.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    main()
