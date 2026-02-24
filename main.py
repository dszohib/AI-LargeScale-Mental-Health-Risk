from fastapi import FastAPI
from pydantic import BaseModel
from risk_engine import predict_risk

app = FastAPI(title="National Mental Health Risk Model")

class Person(BaseModel):
    age: int
    region: str
    employment_status: str
    income: int
    sleep_hours: int
    exercise_frequency: int
    social_support_score: int
    anxiety_score: int
    depression_score: int
    therapy_history: int
    medication: int
    crisis_history: int

@app.post("/predict-risk")
def predict(person: Person):
    risk = predict_risk(person.dict())
    return {"predicted_risk_score": risk}