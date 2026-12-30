import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
if not MODEL_PATH.exists():
    raise RuntimeError("model.joblib not found. Run `python train.py` first.")

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Movie Box Office Revenue Predictor",
    description="Predict estimated movie revenue from six pre-release features.",
    version="1.0.0",
)

frontend_origin = os.getenv("FRONTEND_ORIGIN", "http://localhost:8080")
allowed_origins = [origin.strip() for origin in frontend_origin.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class MovieFeatures(BaseModel):
    budget: float = Field(ge=0, description="Estimated production budget in USD")
    runtime: float = Field(gt=0, le=500, description="Runtime in minutes")
    genre: str
    original_language: str
    production_country: str
    release_year: int = Field(ge=1800, le=2200)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
def predict(movie: MovieFeatures):
    features = pd.DataFrame([movie.model_dump()])
    predicted_log_revenue = float(model.predict(features)[0])
    predicted_revenue = max(0.0, float(np.expm1(predicted_log_revenue)))
    return {
        "predicted_revenue": round(predicted_revenue, 2),
        "currency": "USD",
        "message": "Estimated box-office revenue",
    }
