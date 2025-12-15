"""
train_forecast_prophet.py  — TUNED VERSION

Outputs:
 - outputs/full_series_time.csv
 - outputs/test_forecast_time.csv
 - outputs/hourly_forecast.json
 - models/forecast_model_prophet_tuned.pkl
 - models/forecast_model_prophet_tuned_meta.pkl
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from prophet import Prophet
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =========================================================
# CONFIG
# =========================================================
DATA_PATH = Path("data/Bill Register 17-18.csv")
DATE_COLUMN = "invoice_date"
FORECAST_DAY = "2017-04-03"
AGG_LEVEL = "H"

START_HOUR = 8
END_HOUR = 20

OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("models")

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# =========================================================
# HOLIDAYS (India)
# =========================================================
def get_indian_holidays():
    return pd.DataFrame({
        'holiday': [
            'republic_day', 'independence_day', 'gandhi_jayanti',
            'diwali', 'holi'
        ],
        'ds': pd.to_datetime([
            "2017-01-26", "2017-08-15", "2017-10-02",
            "2017-10-19", "2017-03-13"
        ])
    })

# =========================================================
# 1. LOAD & CLEAN DATA
# =========================================================
logger.info("📥 Loading dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)

df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce", dayfirst=True)
df = df.dropna(subset=[DATE_COLUMN])
df = df.sort_values(DATE_COLUMN).reset_index(drop=True)

logger.info(f"📌 Rows after cleaning: {len(df)}")

# Hourly aggregation
df["datetime"] = df[DATE_COLUMN].dt.floor(AGG_LEVEL)
ts = df.groupby("datetime").size().reset_index(name="patients")
ts = ts.sort_values("datetime").reset_index(drop=True)
ts["patients"] = ts["patients"].clip(lower=0)

# Save for evaluation
ts.to_csv(OUTPUT_DIR / "full_series_time.csv", index=False)

# =========================================================
# 2. PREPARE PROPHET DATAFRAME
# =========================================================
prophet_df = ts.rename(columns={"datetime": "ds", "patients": "y"})[["ds", "y"]]

# Reindex to continuous hourly series
start, end = prophet_df["ds"].min(), prophet_df["ds"].max()
idx = pd.date_range(start=start, end=end, freq="H")

prophet_df = (
    prophet_df.set_index("ds")
              .reindex(idx)
              .rename_axis("ds")
              .reset_index()
)

prophet_df["y"] = prophet_df["y"].fillna(0).astype(float)

# =========================================================
# 3. TRAIN / TEST SPLIT
# =========================================================
split_idx = int(len(prophet_df) * 0.8)
train_df = prophet_df.iloc[:split_idx].copy()
test_df = prophet_df.iloc[split_idx:].copy()

logger.info(f"🧪 Train range: {train_df['ds'].min()} → {train_df['ds'].max()} ({len(train_df)} hrs)")
logger.info(f"🧪 Test  range: {test_df['ds'].min()} → {test_df['ds'].max()} ({len(test_df)} hrs)")

# =========================================================
# 4. TUNED PROPHET MODEL
# =========================================================
logger.info("⚙️ Initializing tuned Prophet model...")

m = Prophet(
    daily_seasonality=True,
    weekly_seasonality=True,
    yearly_seasonality=False,
    seasonality_mode="multiplicative",     # better for OPD
    changepoint_prior_scale=0.3,           # more flexible trend
    seasonality_prior_scale=10,            # stronger seasonal pattern
    holidays_prior_scale=10,
    interval_width=0.85
)

# Add Indian holidays
holidays = get_indian_holidays()
m.holidays = holidays

# Add hourly seasonality
m.add_seasonality(
    name='hourly',
    period=24,
    fourier_order=10
)

# Add weekly custom seasonality
m.add_seasonality(
    name='weekly_custom',
    period=7,
    fourier_order=6
)

logger.info("🚀 Fitting tuned Prophet model (takes time)...")
m.fit(train_df)

# =========================================================
# 5. FULL FORECAST (MERGED TRAIN + TEST)
# =========================================================
future = prophet_df[["ds"]]
forecast = m.predict(future)

merged = prophet_df.merge(
    forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]],
    on="ds", how="left"
)

merged["yhat"] = merged["yhat"].clip(lower=0)
merged["yhat_lower"] = merged["yhat_lower"].clip(lower=0)
merged["yhat_upper"] = merged["yhat_upper"].clip(lower=0)

merged.to_csv(OUTPUT_DIR / "test_forecast_time.csv", index=False)

# =========================================================
# 6. 12-HOUR OPD DAY SLICE (JSON)
# =========================================================
forecast_day = pd.to_datetime(FORECAST_DAY).date()

mask = (
    (merged["ds"].dt.date == forecast_day) &
    (merged["ds"].dt.hour >= START_HOUR) &
    (merged["ds"].dt.hour < END_HOUR)
)

slice_12 = merged.loc[mask, ["ds", "y", "yhat", "yhat_lower", "yhat_upper"]]
slice_12.to_json(OUTPUT_DIR / "hourly_forecast.json", orient="records", date_format="iso")

logger.info(f"🕒 Rows in hourly_forecast.json: {len(slice_12)}")

# =========================================================
# 7. SAVE MODEL + META
# =========================================================
meta = {
    "model": "prophet_tuned",
    "params": {
        "seasonality_mode": "multiplicative",
        "changepoint_prior_scale": 0.3,
        "seasonality_prior_scale": 10,
        "holidays_prior_scale": 10
    },
    "train_range": (str(train_df["ds"].min()), str(train_df["ds"].max())),
    "test_range": (str(test_df["ds"].min()), str(test_df["ds"].max()))
}

joblib.dump(meta, MODEL_DIR / "forecast_model_prophet_tuned_meta.pkl")

try:
    joblib.dump(m, MODEL_DIR / "forecast_model_prophet_tuned.pkl")
    logger.info("📦 Tuned Prophet model saved successfully.")
except Exception as e:
    logger.warning("⚠️ Prophet model pickling failed. Meta saved. Error: %s", e)

logger.info("🎉 Tuned Prophet training completed successfully!")
logger.info("📁 Outputs in outputs/ and models/")
