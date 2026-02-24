import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/national_mental_health_dataset.csv")

# Encode categorical
le_region = LabelEncoder()
le_employment = LabelEncoder()

df["region"] = le_region.fit_transform(df["region"])
df["employment_status"] = le_employment.fit_transform(df["employment_status"])

X = df.drop("risk_score", axis=1)
y = df["risk_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

joblib.dump(model, "models/risk_model.pkl")
joblib.dump(le_region, "models/region_encoder.pkl")
joblib.dump(le_employment, "models/employment_encoder.pkl")

print("Large-scale risk model trained.")