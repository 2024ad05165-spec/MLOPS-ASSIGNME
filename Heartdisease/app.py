from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("C:/Users\Dell\PycharmProjects\MLOPSAssignment\models\model.pkl")
scaler = joblib.load("C:/Users\Dell\PycharmProjects\MLOPSAssignment\models\scaler.pkl")

@app.get("/")
def home():
    return {"message":"Heart Disease Prediction API"}

@app.post("/predict")
def predict(data: dict):

    values = np.array(list(data.values())).reshape(1,-1)

    values = scaler.transform(values)

    prediction = model.predict(values)[0]

    probability = model.predict_proba(values).max()

    return {
        "prediction": int(prediction),
        "confidence": float(probability)
    }