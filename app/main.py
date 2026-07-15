from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.features import extract_features, features_to_ordered_list

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = joblib.load(os.path.join(BASE_DIR, "models", "phishing_model.joblib"))
COLUMNS = joblib.load(os.path.join(BASE_DIR, "models", "feature_columns.joblib"))

app = FastAPI(title="Phishing URL Detector API")


class URLRequest(BaseModel):
    url: str


@app.get("/")
def root():
    return {"status": "ok", "message": "Phishing URL Detector API is running."}


@app.post("/predict")
def predict(request: URLRequest):
    features = extract_features(request.url)
    row = features_to_ordered_list(features, COLUMNS)
    X = pd.DataFrame([row], columns=COLUMNS)

    prediction = int(MODEL.predict(X)[0])
    probability = float(MODEL.predict_proba(X)[0][prediction])

    return {
        "url": request.url,
        "prediction": "phishing" if prediction == 1 else "legitimate",
        "confidence": round(probability, 4),
    }