from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np

app = FastAPI(title="Mall Customer Decision Tree API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://mall-customer-tree-frontend-final.vercel.app"],  
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("models/decision_tree_model.pkl")
scaler = joblib.load("models/scaler.pkl")

@app.get("/")
def root():
    return {"message": "Decision Tree API is live"}

@app.post("/predict")
def predict(data: dict):
    features = np.array([[data["gender"], data["age"], data["income"]]])
    features = scaler.transform(features)
    prediction = model.predict(features)[0]

    return {"prediction": int(prediction)}
