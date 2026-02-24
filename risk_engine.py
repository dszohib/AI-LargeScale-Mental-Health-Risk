import joblib
import numpy as np

model = joblib.load("models/risk_model.pkl")
region_encoder = joblib.load("models/region_encoder.pkl")
employment_encoder = joblib.load("models/employment_encoder.pkl")

def predict_risk(input_data):
    input_data["region"] = region_encoder.transform([input_data["region"]])[0]
    input_data["employment_status"] = employment_encoder.transform([input_data["employment_status"]])[0]

    values = np.array(list(input_data.values())).reshape(1, -1)
    risk = model.predict(values)[0]
    return round(float(risk), 3)