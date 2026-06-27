from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import pathlib
import joblib
import numpy as np

# Initialize FastAPI application
app = FastAPI(title="Real-Time Fraud Detection API", version="1.0")

# Define the absolute path to your saved model
BASE_DIR = pathlib.Path(__file__).parent.resolve()
MODEL_PATH = BASE_DIR / "model.pkl"

# Global variable to hold the model in memory
model = None

# This block runs automatically when the server starts up
@app.on_event("startup")
def load_model():
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"❌ Cannot start API. Model file not found at: {MODEL_PATH}")
    
    print("⏳ Loading Random Forest model into memory...")
    model = joblib.load(MODEL_PATH)
    print("🚀 Model loaded successfully! API is ready to accept requests.")

# Define the structural template for incoming data using Pydantic
# The credit card dataset expects exactly 30 values: [Time, V1...V28, Amount]
class TransactionData(BaseModel):
    features: List[float]

@app.get("/")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict")
def predict_fraud(transaction: TransactionData):
    # Validation check to ensure the payload shape matches the model expectations
    if len(transaction.features) != 30:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid feature count. Expected 30 features, got {len(transaction.features)}"
        )
    
    # Convert the list to a 2D NumPy array format required by scikit-learn
    input_data = np.array([transaction.features])
    
    # Generate prediction (0 = Safe, 1 = Fraud) and confidence scores
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    fraud_probability = probabilities[1] # Probability of class 1 (Fraud)

    return {
        "is_fraud": int(prediction),
        "fraud_probability": round(float(fraud_probability), 4),
        "verdict": "FRAUD DETECTED" if prediction == 1 else "TRANSACTION SAFE"
    }