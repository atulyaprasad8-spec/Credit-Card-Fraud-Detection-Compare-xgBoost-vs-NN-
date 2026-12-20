from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
from xgboost import XGBClassifier

ml_models = {}

# Load the model once at startup and clean up on shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    model = XGBClassifier()
    model.load_model("xgb_fraud_model.json")
    ml_models["xgb"] = model
    yield
    ml_models.clear()

app = FastAPI(title="Credit Card Fraud Detection API", lifespan=lifespan)

# Define expected input format (list of feature values in the same order as your CSV)
class Transaction(BaseModel):
    features: list[float]

@app.get("/")
def health_check():
    return {"status": "running", "model": "XGBoost Fraud Detector"}

@app.post("/predict")
def predict_fraud(tx: Transaction):
    model = ml_models["xgb"]
    
    # Validate feature count matches what the model was trained on
    expected_features = model.n_features_in_
    if len(tx.features) != expected_features:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {expected_features} features, got {len(tx.features)}."
        )

    X = np.array(tx.features, dtype=float).reshape(1, -1)
    prob = float(model.predict_proba(X)[0, 1])
    is_fraud = prob >= 0.5

    return {
        "is_fraud": is_fraud,
        "fraud_probability": round(prob, 4)
    }