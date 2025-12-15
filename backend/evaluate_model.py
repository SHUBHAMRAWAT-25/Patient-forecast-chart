import pandas as pd
import numpy as np
from pathlib import Path

# --- PATH SETUP ---
BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

FULL_SERIES_PATH = OUTPUT_DIR / "full_series_time.csv"
TEST_FORECAST_PATH = OUTPUT_DIR / "test_forecast_time.csv"


def evaluate_hourly():
    print("📥 Loading datasets...")

    # ============================
    # Load actual hourly series
    # ============================
    df_actual = pd.read_csv(FULL_SERIES_PATH)
    df_actual["datetime"] = pd.to_datetime(df_actual["datetime"])
    df_actual = df_actual.rename(columns={"patients": "actual_patients"})

    # ============================
    # Load merged Prophet predictions
    # ============================
    df_pred = pd.read_csv(TEST_FORECAST_PATH)
    df_pred["ds"] = pd.to_datetime(df_pred["ds"])

    df_pred.rename(
        columns={
            "ds": "datetime",
            "y": "actual_patients_from_pred",
            "yhat": "forecast",
            "yhat_lower": "lower_ci",
            "yhat_upper": "upper_ci",
        },
        inplace=True,
    )

    # ============================
    # Merge actuals and predictions
    # ============================
    df = pd.merge(df_actual, df_pred, on="datetime", how="inner")

    # Use *actuals from df_actual only*
    y_true = df["actual_patients"]
    y_pred = df["forecast"]

    print("\n📊 Calculating metrics...")

    # ============================
    # Error Metrics
    # ============================
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    # Tolerance accuracy (% hours within ±X%)
    tol_10 = (np.abs(y_true - y_pred) <= 0.10 * y_true).mean() * 100
    tol_15 = (np.abs(y_true - y_pred) <= 0.15 * y_true).mean() * 100
    tol_20 = (np.abs(y_true - y_pred) <= 0.20 * y_true).mean() * 100

    # Confidence interval coverage
    within_ci = (
        (y_true >= df["lower_ci"]) & (y_true <= df["upper_ci"])
    ).mean() * 100

    # ============================
    # Report
    # ============================
    print("\n📊 HOURLY MODEL EVALUATION REPORT (PROPHET)")
    print("=" * 60)
    print(f"🔹 Hours evaluated : {len(df)}")
    print(
        f"🔹 Date range      : {df['datetime'].min()} → {df['datetime'].max()}"
    )
    print("-" * 60)
    print(f"✅ MAE             : {mae:.2f} patients/hour")
    print(f"✅ RMSE            : {rmse:.2f} patients/hour")
    print("\n📈 TOLERANCE-BASED ACCURACY")
    print(f"✔ ±10%             : {tol_10:.2f}% hours")
    print(f"✔ ±15%             : {tol_15:.2f}% hours")
    print(f"✔ ±20%             : {tol_20:.2f}% hours")
    print("\n📉 CONFIDENCE INTERVAL PERFORMANCE")
    print(f"✔ Actual inside CI : {within_ci:.2f}% hours")
    print("=" * 60)

    # Optional: return metrics for programmatic use
    return {
        "MAE": mae,
        "RMSE": rmse,
        "Tol10": tol_10,
        "Tol15": tol_15,
        "Tol20": tol_20,
        "InsideCI": within_ci,
        "Rows": len(df),
    }


if __name__ == "__main__":
    evaluate_hourly()
