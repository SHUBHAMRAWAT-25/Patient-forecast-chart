from fastapi import APIRouter, HTTPException
import pandas as pd
from pathlib import Path

router = APIRouter(
    prefix="/forecast",
    tags=["Forecast"]
)

# -------------------------------------------------
# PATH CONFIG
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / "outputs"

HOURLY_JSON_PATH = OUTPUT_DIR / "hourly_forecast.json"
FULL_SERIES_PATH = OUTPUT_DIR / "full_series_time.csv"

# -------------------------------------------------
# LOADERS
# -------------------------------------------------
def load_hourly_forecast():
    if not HOURLY_JSON_PATH.exists():
        raise FileNotFoundError("hourly_forecast.json not found. Run train_forecast.py first.")

    df = pd.read_json(HOURLY_JSON_PATH)

    # Rename for frontend compatibility  
    df = df.rename(columns={
        "ds": "datetime",
        "y": "actual_patients"
    })

    # Safety: clip negative values
    for col in ["yhat", "yhat_lower", "yhat_upper", "actual_patients"]:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)

    return df.to_dict(orient="records")

def load_full_series():
    """
    Loads full historical + forecast series
    """
    if not FULL_SERIES_PATH.exists():
        raise FileNotFoundError("full_series_time.csv not found.")

    df = pd.read_csv(FULL_SERIES_PATH)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["actual_patients"] = df["actual_patients"].clip(lower=0)

    return df.to_dict(orient="records")


# -------------------------------------------------
# API ENDPOINTS
# -------------------------------------------------
@router.get("/hourly")
def get_hourly_forecast():
    """
    ✅ 12-hour OPD hourly forecast
    Used by frontend line chart
    """
    try:
        return load_hourly_forecast()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/full-series")
def get_full_series():
    """
    Optional: full historical series (admin / analysis view)
    """
    try:
        return load_full_series()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
