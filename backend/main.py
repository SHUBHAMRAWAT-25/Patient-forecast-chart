from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers.forecast import router as forecast_router

# --- Create FastAPI app ---
app = FastAPI(title="Patient Forecast API", version="1.0")

# --- Enable CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow frontend from any origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Health check endpoint ---
@app.get("/health")
def health():
    return {"status": "ok"}

# --- Include forecast router ---
# This will expose endpoints like /forecast/daily
app.include_router(forecast_router)
