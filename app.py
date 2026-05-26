from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

# Load trained pipeline
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

app = FastAPI()

class InvoiceRequest(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Invoice Expense Classification API Running"}

@app.post("/predict")
def predict(request: InvoiceRequest):

    prediction = model.predict([request.text])[0]

    probabilities = model.predict_proba([request.text])[0]

    confidence = float(np.max(probabilities))

    return {
        "category": prediction,
        "confidence": round(confidence, 2)
    }